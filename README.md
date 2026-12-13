# 用 PyTRIO 训练一个会优化量化因子的 27B Agent

**[读总集篇：从写公式到自主优化因子](COMPLETE_TUTORIAL.md)** · [下载完整复现包](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest) · [SwanLab 公开实验](https://swanlab.cn/@pescn/pytrio-factor-agent)

你花了一下午挑出五只股票，回测一看，还不如把钱平分给三十只。接下来，改个参数，还是换个思路？

我们把光标交给了 27B。它先把公式改得更糟，又自己改了回来。还有一次，新公式明明得分更高，它却说：「证据不足。」

**趁拿铁还热，先跑一遍。** [复现包](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest)不到 1 MB。普通电脑就能离线回放，模型调用费 0 元。重新训练或在线采样另计费。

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

在根目录运行 `python3 plot_series.py` 可从归档重绘新增图表。[绘图源码](plot_series.py) · [五窗选择对照图](figures/window_gains.svg)
