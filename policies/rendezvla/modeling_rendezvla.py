import copy
import logging
import time as clock

import safetensors.torch
import torch
import torch.multiprocessing as mp
from lerobot.constants import ACTION, OBS_ENV_STATE, OBS_STATE

from policies.dynamicvla.modeling_dynamicvla import (
    DynamicVLAPolicy,
    VLAFlowMatching,
    rename_checkpoint_keys,
    standardise_state_dict,
)
from policies.rendezvla.configuration_rendezvla import RendezVLAConfig
from policies.rendezvla.feedback import FeedbackGain
from policies.rendezvla.forecaster import (
    KinematicResidualForecaster,
    RendezvousConditioner,
    before_grasp,
    forecast_loss,
    same_object,
)
from policies.rendezvla.refresh import Track, TrackCorrector

NEW_MODULES = ("model.forecaster.", "model.rendezvous.", "model.feedback.")


class RendezFlowMatching(VLAFlowMatching):
    def __init__(self, config: RendezVLAConfig):
        # Checked here: the config object is filled field by field after its creation
        if config.forecast_horizon < config.chunk_size:
            raise ValueError("forecast_horizon must cover the action chunk")
        if config.refresh_mode not in ("gain", "shift"):
            raise ValueError(f"Unknown refresh_mode: {config.refresh_mode}")
        super().__init__(config)
        self.forecaster = KinematicResidualForecaster(
            in_dim=self.vlm_with_expert.vlm_config.text_config.hidden_size,
            dim=config.forecast_dim,
            heads=config.forecast_heads,
            layers=config.forecast_layers,
            queries=config.forecast_queries,
            horizon=config.forecast_horizon,
            dt=config.control_dt,
            residual=config.forecast_residual,
        )
        self.rendezvous = RendezvousConditioner(
            config.forecast_dim,
            self.vlm_with_expert.expert_hidden_size,
            config.chunk_size,
        )
        # Trained by scripts/train_feedback.py; until then its correction is zero
        self.feedback = FeedbackGain().requires_grad_(False)
        if config.train_forecaster_only:
            for name, param in self.named_parameters():
                param.requires_grad = name.startswith("forecaster.")

    def _condition(self, forecast):
        # Detached: the forecast is trained by its own labels, not bent by the action loss
        return (
            self.rendezvous(forecast.detach()) if self.config.rendezvous_cond else None
        )

    def forecast(self, images, img_masks, lang_tokens, lang_masks, state):
        """The fast path: vision encoder and forecaster, no language model, no denoising."""
        tokens, valid, _ = self._embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state
        )
        return self.forecaster(tokens, valid)

    def forward(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        actions,
        noise=None,
        time=None,
    ):
        """Returns the per-element flow loss and the object forecast."""
        if noise is None:
            noise = self._sample_noise(actions.shape, actions.device)
        if time is None:
            time = self._sample_time(actions.shape[0], actions.device)
        t = time[:, None, None]
        prefix = self._embed_prefix(images, img_masks, lang_tokens, lang_masks, state)
        forecast = self.forecaster(prefix[0], prefix[1])
        losses = self._velocity_loss(
            prefix,
            t * noise + (1 - t) * actions,
            time,
            noise - actions,
            self._condition(forecast),
        )
        return losses, forecast

    def sample_with_forecast(
        self, images, img_masks, lang_tokens, lang_masks, state, noise=None
    ):
        return self.sample_from_prefix(
            self._embed_prefix(images, img_masks, lang_tokens, lang_masks, state), noise
        )

    def sample_from_prefix(self, prefix, noise=None):
        b, device = prefix[0].shape[0], prefix[0].device
        forecast = self.forecaster(prefix[0], prefix[1])
        cond = self._condition(forecast)
        masks, cache = self._encode_prefix(*prefix)

        x = noise
        if x is None:
            x = self._sample_noise(
                (b, self.config.chunk_size, self.config.max_action_dim), device
            )
        # Accumulated like the base sampler: the bfloat16 expert amplifies rounding of t,
        # and an untrained RendezVLA has to reproduce the base policy exactly
        dt = torch.tensor(
            -1.0 / self.config.num_steps, dtype=torch.float32, device=device
        )
        t = torch.tensor(1.0, dtype=torch.float32, device=device)
        for _ in range(self.config.num_steps):
            x = x + dt * self.denoise_step(masks, cache, x, t.expand(b), cond)
            t = t + dt
        return x, forecast

    def sample_actions(self, *args, **kwargs):
        return self.sample_with_forecast(*args, **kwargs)[0]


class RendezVLAPolicy(DynamicVLAPolicy):
    config_class = RendezVLAConfig
    name = "rendezvla"

    def __init__(self, config, dataset_stats=None, ckpt_filename=None):
        super().__init__(config, dataset_stats, ckpt_filename)
        if config.refresh and config.enable_streaming and ckpt_filename is not None:
            ctx = mp.get_context("spawn")
            self.fast_in = ctx.Manager().dict()
            self.fast_out = ctx.Queue(maxsize=1)
            self.fast_worker = ctx.Process(
                target=self._refresh_loop,
                args=(ckpt_filename, config, self.fast_in, self.fast_out),
                daemon=True,
            )
            self.fast_worker.start()
            assert self.fast_out.get() == "initialized"

    def _build_model(self, config):
        return RendezFlowMatching(config)

    @classmethod
    def _load_as_safetensor(cls, model, model_file, map_location, strict):
        """Also accepts a DynamicVLA checkpoint: the added modules then keep their init."""
        state = safetensors.torch.load_file(model_file, device="cpu")
        state = rename_checkpoint_keys(state, "model._orig_mod.//model.")
        state, _ = standardise_state_dict(state, set(model.state_dict().keys()))
        missing, unexpected = model.load_state_dict(state, strict=False)
        new = [k for k in missing if k.startswith(NEW_MODULES)]
        n_new = sum(k.startswith(NEW_MODULES) for k in model.state_dict())
        if len(new) != len(missing) or unexpected or len(new) not in (0, n_new):
            raise RuntimeError(
                f"RendezVLA checkpoint: missing {missing}, unexpected {unexpected}"
            )
        if new:
            logging.warning("Base checkpoint: %d new tensors keep their init", len(new))
        return model

    # ------------------------------------------------------------------- training
    def _model_inputs(self, batch):
        """Normalized batch -> images, image masks, language tokens and masks, state."""
        return (
            *self.prepare_images(batch),
            *self.prepare_language(batch),
            self.prepare_state(batch),
        )

    def _forecast_loss(self, forecast, env, env_pad, ee_pos, gripper):
        horizon = self.config.forecast_horizon
        if env is None or env.ndim != 3 or env.shape[1] != horizon:
            raise ValueError(
                f"{OBS_ENV_STATE} must hold steps 0..{horizon - 1}; "
                "set DATASET.DELTA_TIMESTAMPS.environment"
            )
        valid = same_object(env[..., :3], self.config.label_max_step)
        valid = valid & before_grasp(gripper, horizon)
        if env_pad is not None:
            valid = valid & ~env_pad
        return forecast_loss(
            forecast, env[..., :3] - ee_pos[:, None], env[:, 0, -3:], valid
        )

    def forward(self, batch, noise=None, time=None):
        raw_state = batch[OBS_STATE]
        if raw_state.ndim == 3:
            raw_state = raw_state[:, -1]
        labels = (
            batch.get(OBS_ENV_STATE),
            batch.get(f"{OBS_ENV_STATE}_is_pad"),
            raw_state[:, :3].clone(),
            batch[ACTION][..., -1].clone(),
        )
        batch = self.normalize_targets(self.normalize_inputs(batch))
        inputs = self._model_inputs(batch)

        if self.config.train_forecaster_only:
            loss, info = self._forecast_loss(self.model.forecast(*inputs), *labels)
            return loss, {**info, "loss": loss.item()}

        losses, forecast = self.model(*inputs, self.prepare_action(batch), noise, time)
        if batch.get("action_is_pad") is not None:
            losses = losses * (~batch["action_is_pad"]).unsqueeze(-1)
        loss = losses[:, :, : self.config.max_action_dim].mean()
        info = {"action_loss": loss.item()}
        if self.config.forecast_loss_weight > 0:
            aux, aux_info = self._forecast_loss(forecast, *labels)
            loss = loss + self.config.forecast_loss_weight * aux
            info.update(aux_info)
        info["loss"] = loss.item()
        return loss, info

    # ------------------------------------------------------------------ inference
    def _release_model(self):
        # The action process keeps the small feedback network. In a list, so that moving
        # the policy to a device leaves it on the CPU, where the actions are
        self._gain = [copy.deepcopy(self.model.feedback).float().cpu()]
        super()._release_model()
        self._corrector.gain = self._gain_or_none()

    def _gain_or_none(self):
        gain = getattr(self, "_gain", None)
        return gain[0] if gain and self.config.refresh_mode == "gain" else None

    def reset(self):
        super().reset()
        self._corrector = TrackCorrector(
            self.config.refresh_lead,
            self.config.refresh_sigma,
            self.config.refresh_max_shift,
            self.config.refresh_smooth,
            self._gain_or_none(),
        )
        if hasattr(self, "fast_in"):
            self.fast_in.clear()

    @torch.no_grad()
    def forecast_track(self, batch) -> Track:
        """batch: raw observations with "index" and "episode"."""
        ee_pos = batch[OBS_STATE][:, -1, :3].clone()
        fc = self.model.forecast(*self._model_inputs(self._prepare_batch(dict(batch))))
        return self._to_track(fc, ee_pos, batch)

    @staticmethod
    def _to_track(forecast, ee_pos, batch, actions=None):
        # CPU tensors: CUDA tensors cannot cross the process boundary
        return Track(
            batch.get("episode", 0),
            batch["index"],
            (forecast.pos + ee_pos[:, None]).float().cpu(),
            forecast.log_sigma.float().cpu(),
            None if actions is None else actions[..., :3].float().cpu(),
        )

    def _sample_actions(
        self, batch, images, img_masks, lang_tokens, lang_masks, state, noise
    ):
        actions, self._last_forecast = self.model.sample_with_forecast(
            images, img_masks, lang_tokens, lang_masks, state, noise
        )
        return actions

    def _plan_info(self, batch, actions):
        return self._to_track(
            self._last_forecast, batch["raw_state"][:, :3], batch, actions
        )

    @classmethod
    @torch.no_grad()
    def _refresh_loop(cls, pretrained_model, config, fast_in, fast_out):
        logging.basicConfig(level=logging.INFO)
        policy = cls.from_pretrained(pretrained_model, config=config).eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        policy = policy.to(device)
        fast_out.put("initialized")
        while True:
            try:
                batch = fast_in.pop("obs", None)
            except (EOFError, ConnectionError):  # the policy process is gone
                return
            if batch is None:
                clock.sleep(0.001)
                continue
            tick = clock.perf_counter()
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            track = policy.forecast_track(batch)
            # Same convention as the action worker: stretch latency to simulation time
            scale = batch.get("dt_scale") or 1.0
            if scale > 1.0:
                clock.sleep((clock.perf_counter() - tick) * (scale - 1.0))
            fast_out.put(track)

    def _get_streaming_action(self, batch, noise=None):
        batch = {**batch, "episode": self._episode}
        if hasattr(self, "fast_in"):
            self.fast_in["obs"] = batch
            if not self.fast_out.empty():
                track = self.fast_out.get_nowait()
                if track.episode == self._episode:
                    self._corrector.update(track)
        return super()._get_streaming_action(batch, noise)

    def _finalize_action(self, entry):
        if not self.config.refresh:
            return entry["action"]
        return self._corrector(entry["action"], entry["index"], entry["plan"])
