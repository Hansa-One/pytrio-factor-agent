# 用 PyTRIO 训练一个会优化量化因子的 27B Agent

从 [总集篇](COMPLETE_TUTORIAL.md) 阅读完整实验，或直接进入 [第三篇：让 27B 自己改因子](PART_3_REVISION_TRAIN.md)。

[下载完整复现包](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest) · [SwanLab 单步微调](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/fkpy1wl6) · [SwanLab 五窗评估](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/io92x5jc)

解压后在工程根目录运行 `python3 -m quant_tutorial.revision_decision_report`，只用 Python 3.11+ 标准库，不调用付费服务。

四个可评分窗口相对原式平均 +2.146 个百分点。更新前后对同一批候选选择相同，不能将增量归因于最后一步微调。第五个窗口因缺失估值未评分。
