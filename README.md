# 用 PyTRIO 训练一个会优化量化因子的 27B Agent

**[打不过量化，就加入量化？普通人的第一次量化实验](COMPLETE_TUTORIAL.md)**

给两份选股名单各 100 元，2025 年 10 月原式变成 102.87 元，AI 改式变成 108.20 元。换到 2023 年，两边却都亏了。[看两次回测](COMPLETE_TUTORIAL.md) · [复现指南](REPRODUCE.md)

![各窗口相对原式的收益差](figures/review_payoff.svg)

[下载复现包](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest) · [打开完整图文](COMPLETE_TUTORIAL.md) · [SwanLab 实验](https://swanlab.cn/@pescn/pytrio-factor-agent)

按 [PyTRIO 公开标价](https://pytrio.com/home/pricing)和归档用量估算，第一篇约 1.22 元，第二篇约 0.07 元，第三篇新版约 0.53 元，**三篇主线约 1.82 元**。再加第一篇双模型盲测、第二篇四种子配对评测及第三篇扩展评测，合计约 **2.30 元**。非实扣账单，不包括旧版训练和额外试跑。[费用明细](COMPLETE_TUTORIAL.md#三篇一起跑怎么算钱)

![三阶段训练与验收](figures/pipeline.svg)

| 从哪篇读起 | 你可以复算什么 |
|---|---|
| [第一篇：先别急着微调](reproduce/alpha101_sft/README.md) | 144 题里，多少错在输出格式，多少错在公式本身？ |
| [第二篇：只给三次回测机会](reproduce/feedback_rl/README.md) | 同一条放量因子，模型为什么一次换式、一次退回原式？ |
| [第三篇：从 16/24 到 24/24](PART_3_REVISION_TRAIN.md) | 模型能否胜过原式？更新前的模型会不会做出相同选择？ |

### 不用账号，先跑一次

解压后进入工程根目录，使用 Python 3.11+ 标准库运行：

```sh
python3 -m quant_tutorial.review_lab --transfer
```

同题按规则答对 16/24 → 24/24。另让第二篇模型在 2024 年重新提案，判断命中 3/7 → 7/7。把门槛写进提示也能满分。按规则答对不等于预测对股价，见[完整逐窗对照](PART_3_REVISION_TRAIN.md)。

![更新前后与明示判据的比较](figures/review_grading.svg)

[公开训练曲线](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/9sx8e74u) · [逐步日志](examples/review-lab/steps.jsonl) · [24 题原答](examples/review-lab/answers.jsonl) · [新提案对照](examples/review-lab/transfer/report.json)

`python3 plot_review_lab.py` 重绘新版第三篇。`python3 plot_volume_case.py` 重画首周换股与净值，`python3 plot_series.py` 重绘训练流程及历史图表。旧一轮结果见[历史版本](https://github.com/Hansa-One/pytrio-factor-agent/tree/v1.3.3)。
