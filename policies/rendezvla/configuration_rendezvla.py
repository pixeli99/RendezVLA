"""RendezVLA: plans age slowly, positions age fast. Refresh only what expires."""

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig

from policies.dynamicvla.configuration_dynamicvla import DynamicVLAConfig


@PreTrainedConfig.register_subclass("rendezvla")
@dataclass
class RendezVLAConfig(DynamicVLAConfig):
    control_dt: float = 0.04  # seconds per action step
    # Object forecaster
    forecast_horizon: int = 28  # steps; the action chunk plus the actuation lead
    forecast_dim: int = 256
    forecast_layers: int = 2
    forecast_heads: int = 8
    forecast_queries: int = 4
    forecast_residual: bool = True  # False: constant-velocity ablation
    forecast_loss_weight: float = 0.1
    label_max_step: float = 0.06  # metres per step; more is a change of target object
    train_forecaster_only: bool = False
    # Condition every action token on the object at its own execution time
    rendezvous_cond: bool = True
    # Refresh (streaming inference only)
    refresh: bool = False
    refresh_mode: str = "gain"  # "gain": learned feedback; "shift": move with the object
    refresh_lead: int = 6  # steps from command to effect
    refresh_sigma: float = 0.05  # "shift" only; metres, std that halves the correction
    refresh_max_shift: float = 0.3  # metres
    refresh_smooth: float = 0.5  # "shift" only
