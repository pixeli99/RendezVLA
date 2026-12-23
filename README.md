# RendezVLA

> 计划过期得慢，位置过期得快。只刷新会过期的部分。

面向动态物体抓取的 VLA，基于 [DynamicVLA](https://github.com/hzxie/DynamicVLA) 修改。**研究原型，尚无仿真或真机成功率。**

## 想法

VLA 推理时物体还在动，等动作执行时，它依据的位置已经过期。常见做法是加速整个模型，但"怎么抓"几秒内都有效，真正过期的只有"在哪抓"。所以把两者拆开：

```
慢：VLA ────────► 动作 chunk + 当时预测的物体轨迹
                          │
快：轨迹预测头 ──► 最新轨迹 ──► 执行动作 = 原动作 + K ·（新预测 − 旧预测）
```

- **轨迹预测头**：匀速 + 残差 + 不确定度，只用图像，不经过语言模型和去噪。
- **逐步条件**：第 i 个动作 token 知道第 i 步物体在哪。零初始化，训练前与原版输出一致。
- **反馈增益**：慢的 VLA 给计划，小网络给增益 K，决定手该跟多少。物体按预期走时修正严格为 0，预测头的固定偏差会抵消；夹爪闭合后不再跟随。

## 结果

**目前只有录像上的指令误差，没有成功率。** 数据是 208 条 DOM 测试轨迹（训练未使用），误差指抓取前的指令位置与专家指令的距离。VLA 用 DynamicVLA 公开权重，不做改动。

**实时回放**：按 25 Hz 把录像喂给真实的多进程流程，延迟是真实推理延迟：

| 去噪步数 | 轨迹 | DynamicVLA | RendezVLA | 变化（95% 区间） |
|---|---|---|---|---|
| 10（原版） | 全部 | 2.44 cm | **1.63 cm** | −33%（−38 到 −27） |
| 10（原版） | 运动物体 | 3.32 cm | **2.20 cm** | −34%（−41 到 −24） |
| 2 | 全部 | 1.24 cm | **1.11 cm** | −10%（−14 到 −7） |
| 2 | 运动物体 | 1.58 cm | 1.46 cm | −8%，不显著 |

延迟越大，刷新越有用。去噪减到 2 步后延迟本来就低，优势很小，全部轨迹的中位数还略差（0.74 → 0.84 cm）。

**消融**（手臂开始移动后，假设延迟 320 ms，之后执行 8 步）：

| 方法 | 全部（207） | 运动物体（142） |
|---|---|---|
| DynamicVLA | 1.70 cm | 2.15 cm |
| + 固定平移（K = 1） | 2.01 cm | 2.19 cm |
| + 残差网络，不给新位置 | 1.67 cm | 2.10 cm |
| + 残差网络 | 1.15 cm | 1.24 cm |
| **+ 反馈增益** | **1.21 cm** | **1.29 cm** |
| + 反馈增益，用真实物体状态训练 | 1.37 cm | 1.51 cm |

- 提升来自新的物体位置：不给新位置时几乎没有改善。
- 录像里的手臂由专家控制，新画面可能透露专家的动作。最后一行训练时接触不到这类信息，仍有 −19% / −30%，可作保守估计。
- 残差网络略准；增益的好处是没有新消息就不改动作。
- 方法在看过测试集结果后改过（补上手臂开始移动前的计划），所以测试集不是完全没碰过。

## 安装

环境、数据、权重和仿真器的准备见 [DynamicVLA](https://github.com/hzxie/DynamicVLA)。已用 Python 3.12、PyTorch 2.8、transformers 4.57.1、lerobot 0.3.3 测试。

## 训练

`CKPT` 为 DynamicVLA 公开权重的目录。

```bash
# 只训轨迹预测头
torchrun --nproc_per_node=8 --standalone run.py -c configs/forecaster.yaml -p CKPT -d hzxie/DOM
# 完整方法
torchrun --nproc_per_node=8 --standalone run.py -c configs/rendezvla.yaml -p CKPT -d hzxie/DOM
# 公平基线：原版模型，同样的数据、步数和学习率
torchrun --nproc_per_node=8 --standalone run.py -c configs/dynamicvla_finetune.yaml -p CKPT -d hzxie/DOM
```

不改动 VLA，只训练预测头和反馈增益（即上面的结果，单卡即可）：

```bash
python scripts/download_dom_subset.py DOM   # 1 万条，约 10 GB
A="--ckpt CKPT --cache CACHE --data DOM"
python scripts/cache_features.py --ckpt CKPT --data DOM --out CACHE --split train --stride 2
python scripts/cache_features.py --ckpt CKPT --data DOM --out CACHE --split test
python scripts/cache_plans.py $A --split train
python scripts/cache_plans.py $A --split test
python scripts/train_forecaster.py $A --out runs/forecaster --fold 0   # 用一半轨迹
python scripts/train_feedback.py --cache CACHE --forecaster runs/forecaster --out runs/feedback --test   # 用另一半
python scripts/assemble_checkpoint.py --ckpt CKPT --forecaster runs/forecaster --feedback runs/feedback --out OURS
```

增益网络会适应预测头的习惯，两者必须配套；重训预测头或 VLA 后，增益网络也要重训。

## 推理与评测

拼好的权重默认开启刷新（`config.json` 里的 `"refresh": true`），其余与 DynamicVLA 相同：

```bash
# 录像实时回放，不需要仿真器
python scripts/replay_streaming.py -p OURS -d DOM --out ours.json
python scripts/replay_streaming.py -p CKPT -d DOM --out base.json --no_refresh
python scripts/compare_replays.py base.npy ours.npy
# 仿真评测
python scripts/inference.py -p OURS -r euler -d -s
python scripts/compare_runs.py BASELINE_DIR OURS_DIR   # 按环境配对，评测需带 --save
```

## 测试

```bash
python -m pytest -q tests
python scripts/check_rendezvla.py --ckpt CKPT --data DOM_SUBSET   # 需要 GPU
```

## 代码

| 文件 | 内容 |
|---|---|
| `policies/rendezvla/forecaster.py` | 轨迹预测头、逐步条件、损失 |
| `policies/rendezvla/feedback.py` | 反馈增益 |
| `policies/rendezvla/refresh.py` | 执行时刷新 |
| `policies/rendezvla/modeling_rendezvla.py` | 策略与快慢两个推理进程 |

另外修了上游的几处问题：兼容 DOM 的 `long_horizon` 任务名和空的物体名，torchcodec 不可用时用 PyAV 解码，微调时沿用权重自带的归一化，重置后丢弃上一个任务未算完的动作。

## 局限

- 录像不会对动作做出反应，结论要靠仿真验证。
- 评测按真实时间运行，结果受硬件影响；固定延迟的评测还没做。
- 预测头需要物体位置标签，目前来自仿真。

## 相关工作

[Aegis-VLA](https://arxiv.org/abs/2611.33993) 同样在冻结的 DynamicVLA 上加轨迹预测和修正，但每个 chunk 只用同一次观测修正一次；这里在执行途中用新观测反复修正。

## 许可

沿用 [S-Lab License 1.0](LICENSE)，仅限非商用。原始代码版权归 DynamicVLA 作者所有。
