# RendezVLA

> 计划过期得慢，位置过期得快。只刷新会过期的部分。

面向动态物体抓取的 VLA，基于 [DynamicVLA](https://github.com/hzxie/DynamicVLA) 修改。**研究原型，尚无仿真或真机成功率。**

## 想法

VLA 推理时物体还在动，等动作执行时，它依据的位置已经过期。常见做法是加速整个模型，但"怎么抓"几秒内都有效，真正过期的只有"在哪抓"。所以把两者拆开：

```
慢：VLA ────────► 动作 chunk + 当时预测的物体轨迹
                          │
快：轨迹预测头 ──► 最新轨迹 ──► 执行动作 = 原动作 + w ·（新预测 − 旧预测）
```

- **轨迹预测头**：匀速 + 残差 + 不确定度，只用图像，不经过语言模型和去噪。
- **逐步条件**：第 i 个动作 token 知道第 i 步物体在哪。零初始化，训练前与原版输出一致。
- **位置刷新**：只把物体位移的变化量加到动作上。物体按预期走时几乎不改动作，预测头的固定偏差会抵消；夹爪闭合后停止跟随，不确定时少跟。

## 初步依据

159 条 DOM 专家轨迹，抓取前、物体速度 > 0.15 m/s，匀速外推的平均误差：

| 推理延迟 | 只在开始时预测 | 执行中刷新 |
|---|---|---|
| 0 ms | 1.36 cm | 0.88 cm |
| 160 ms | 2.51 cm | 0.88 cm |
| 320 ms | 4.03 cm | 0.79 cm |

输入是**真实**位置和速度，所以这是上限，不是模型成绩。用 `python scripts/analyze_motion.py DOM_DIR` 可在自己的数据上计算。

耗时（同一张卡，单样本，中位数）：完整推理约 254 ms，刷新一次约 27 ms，低于 40 ms 的控制周期。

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

## 推理与评测

在权重的 `config.json` 里设 `"refresh": true` 开启位置刷新，其余与 DynamicVLA 相同：

```bash
python scripts/inference.py -p CKPT -r euler -d -s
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
| `policies/rendezvla/refresh.py` | 位置刷新 |
| `policies/rendezvla/modeling_rendezvla.py` | 策略与快慢两个推理进程 |

另外修了上游的几处问题：兼容 DOM 的 `long_horizon` 任务名，torchcodec 不可用时用 PyAV 解码，微调时沿用权重自带的归一化。

## 局限

- 预测头还没有正式训练，精度未知。
- 评测按真实时间运行，结果受硬件影响；固定延迟的评测还没做。
- 预测头需要物体位置标签，目前来自仿真。

## 许可

沿用 [S-Lab License 1.0](LICENSE)，仅限非商用。原始代码版权归 DynamicVLA 作者所有。
