# 普通人的第一次 AI 量化实验

**[先看故事：打不过量化，就加入量化？](COMPLETE_TUTORIAL.md)** · [下载实验包](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest) · [数据与操作指南](REPRODUCE.md)

「这只股票放量了，后面有戏。」把符合这句话的股票都找出来，拿一周试试，已经是一次量化研究。再让 AI 改一改你的规则。等它交回两份方案，最后由你教它怎么选。

| 你想先体验什么？ | 从这里开始 |
|---|---|
| 把中文选股经验写成公式 | [第一篇：先把想法写对](reproduce/alpha101_sft/README.md) |
| 让 AI 自己看回测、改思路 | [第二篇：给它三次机会](reproduce/feedback_rl/README.md) |
| 让模型学你的研究习惯 | [第三篇：用自己的选择训练模型](PART_3_REVISION_TRAIN.md) |

![两种模拟偏好在同一批选择题上的差别](figures/preferences.svg)

不用账号，解压后运行 `python3 -m quant_tutorial.style_lab`，看看两个模型在哪里选得不同。要把其中一个老师换成自己，从 `python3 -m quant_tutorial.style_lab --label my-choices.json` 开始。两条命令均不计费。

按 [PyTRIO 标价](https://pytrio.com/home/pricing)和本次用量估算，从第一篇到训练一份自己的偏好模型约 **1.63 元**。加上前两篇可选配对评测、再训练另一种风格，约 **2.38 元**。非实扣账单。[逐项核算](https://github.com/Hansa-One/pytrio-factor-agent/blob/main/COMPLETE_TUTORIAL.md#三篇一起跑怎么算钱)

[注册 PyTRIO](https://pytrio.com/) · [第一次免费预检](REPRODUCE.md#d-用自己的账号从头训练) · [SwanLab 低回撤版](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/ca1miv2q) · [高超额版](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/dibum6qv)

![从写对到修改，再到训练偏好](figures/pipeline.svg)
