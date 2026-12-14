# 用 PyTRIO 训练一个会优化量化因子的 27B Agent

**[我让 AI 改了个放量选股公式。头四周，它周周输给原版](COMPLETE_TUTORIAL.md)**

第一周只换了一只，换进去的跌得更多。六周后，原式亏 12.91%，新式亏 1.17%。[看首周 K 线](figures/volume_candles.svg) · [数据集准备和复现命令](REPRODUCE.md)

![六周扣费净值](figures/volume_wealth.svg)

[下载复现包](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest) · [打开完整图文](COMPLETE_TUTORIAL.md) · [SwanLab 实验](https://swanlab.cn/@pescn/pytrio-factor-agent)

想自己试？从教 27B 写公式，到它自己改公式、跑完五个窗口，按 [PyTRIO 标价](https://pytrio.com/home/pricing)和归档用量估算，**三篇主线约 1.43 元**。再用自己的模型重跑两组配对评测，合计约 **1.86 元**。这是模型费用估算，不是实扣账单。[查看三篇费用明细](COMPLETE_TUTORIAL.md#三篇一起跑怎么算钱) · [免费训练预检](reproduce/alpha101_sft/README.md#先预检再决定是否训练)

![三阶段训练与验收](figures/pipeline.svg)

| 从哪篇读起 | 你可以复算什么 |
|---|---|
| [第一篇：先别急着微调](reproduce/alpha101_sft/README.md) | 144 题里，多少错在输出格式，多少错在公式本身？ |
| [第二篇：只给三次回测机会](reproduce/feedback_rl/README.md) | 同一条放量因子，模型为什么一次换式、一次退回原式？ |
| [第三篇：分数更高，为什么没换？](PART_3_REVISION_TRAIN.md) | 模型能否胜过原式？更新前的模型会不会做出相同选择？ |

### 不用账号，先跑一次

解压后进入工程根目录，使用 Python 3.11+ 标准库运行：

```sh
python3 -m quant_tutorial.revision_decision_report
```

五个历史窗口中，第四窗缺少开盘估值。其余四窗相对原式三胜一平，平均多 **2.146 个百分点**。更新前后对相同候选的选择一致，所以不能把这部分改善归功于最后一步微调。

[冻结规则](examples/self-edit-v1/plan.json) · [逐窗原始结果](examples/self-edit-v1/report.json) · [SwanLab 单步训练](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/fkpy1wl6) · [SwanLab 五窗评估](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/io92x5jc)

在根目录运行 `python3 plot_volume_case.py` 重绘首周换股与六周表现，运行 `python3 plot_series.py` 重绘训练图表。[绘图源码](plot_series.py) · [五窗选择对照图](figures/window_gains.svg)
