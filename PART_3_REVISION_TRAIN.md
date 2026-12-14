# 第三篇｜同一张回测单，你选 A，朋友选 B。能不能各自教出一个助手？

[总集篇](COMPLETE_TUTORIAL.md) · [第一篇：写公式](reproduce/alpha101_sft/README.md) · [第二篇：让模型自己改因子](reproduce/feedback_rl/README.md) · [下载实验包](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest)

先看两条真实回测。假如这个周末只有时间细看其中一条，你想先研究哪份？

| 2025 年 8–9 月，同一个股票池 | 比 30 只平分多赚了多少 | 从高点最多回落了多少 |
|---|---:|---:|
| A：按过去五天的涨幅排名 | 3.01 个百分点 | 9.58% |
| B：把每天的放量幅度取五日平均，再排名 | 5.21 个百分点 | 10.80% |

最后一列叫**最大回撤**。比如账户从 100 元涨到 120 元，又跌到 108 元，你仍然赚着钱，但从高点算已经回落了 10%。这里按周结算点计算，所以看不到周中一度跌了多少。

<details>
<summary>展开看三份模型的回答</summary>

第二篇的模型选了 B。我们拿它做了两次独立训练，低回撤版改选 A，高超额版仍选 B。这道题的编号是 `2025-08-01/3-6`。两个版本看见的文字完全一样。

</details>

在解压目录运行 `python3 -m quant_tutorial.style_lab`，可以直接读回三份原答。它只需要 Python 3.11+，不联网。你会看到 `A` 和 `B` 两张卡的超额、回撤、换手，以及两版模型意见不同的题。想先自己选，直接跳到[个人标注](#换成自己的选择)。

## 两个模型的分歧，来自两份不同的答卷

这回我们用真实回测模拟两位研究者的示范，不是真实客户的交易记录。甲遇到两难，总选回撤小的。乙更看重相对基准多赚了多少。两人都在挑下一步值得研究的方案。

从第二篇同一个 27B 存档出发，分别训练两份 LoRA。两边看到的题目、顺序和训练步数都一样，唯一换掉的是示范答案。每位研究者为 24 对公式给出选择，再把 A、B 的位置对调，同一个选择换成对应的新字母，得到 48 条示范。这样模型只记「挑左边」就行不通了。

考题是另 20 对方案。其中 8 对不难选：回撤较小的那一份，净超额也更高。剩下 **12 对才要做取舍**。每对调换位置再问一次，合计 24 次。

![同题交换顺序，比较训练前、低回撤版和高超额版的选择](figures/preferences.svg)

训练前，模型 24 次里有 20 次选了净超额更高的，只有 4 次选回撤更小的。练完之后，低回撤版 24 次都选了回撤较小的一边，高超额版 24 次都选了净超额较高的一边。再把那 8 对没有分歧的方案加回来，两个版本在全部 20 对题里都经得起换位：字母变了，选中的方案不变。

## 这 24 道题究竟考了什么？

回测程序先算好数字，并在题面标出哪一份回撤小、哪一份净超额高。模型不用做算术，看不到偏好名称、研究者身份或未来收益，只回答 A 或 B。它学的是**两项指标不能兼得时优先听谁的**。这不是收益预测，也没有拿模拟标签冒充某位投资者的真实经验。

| 数据 | 做法 |
|---|---|
| 训练 | 2022、2023 年各取 9–10 月与 10–11 月，时段有重叠。每窗从八条公式的组合中确定六对 |
| 评测 | 2025 年 2–3、5–6、8–9 月及 2026 年 2–3 月，每窗五对。2025 年 11–12 月缺有效开盘估值，跳过 |
| 取样 | 剔除任一指标打平的组合，按内容哈希排序。训练每窗最多四对分歧题，测试每窗三对。每对交换位置再问一次，两次不算独立行情 |
| 训练 | `Qwen/Qwen3.8-27B`，从第二篇的完整 state 各自恢复，重新初始化优化器。每批 12 条，3 轮共 12 步，学习率 `5e-5`，只监督选择字母和 EOS |
| 采样 | 温度 0、种子 17，更新前和两份更新后权重各答 40 次，保留各题第一次返回 |

[同一份题面与公式](examples/style-lab/cards.json) · [题卡生成器](quant_tutorial/style_lab.py) · [训练器](quant_tutorial/style_run.py) · [训练前](examples/style-lab/before.jsonl) · [低回撤版](examples/style-lab/drawdown.jsonl) · [高超额版](examples/style-lab/return.jsonl)

在准备好[魔搭历史行情](REPRODUCE.md#b-下载哪一份行情)后执行 `python -m quant_tutorial.style_lab --rebuild`，会从日线重新选股、计算周净值和回撤，并与公开卡片逐项比较。策略同池、同周、同成本。净超额是扣费后相对同池等权的百分点差，换手是整窗累计交易额相对组合的比例之和。

## 换成自己的选择

不必先给自己贴上「稳健」或「进取」的标签。你也许愿意为更高的收益多承受一点回撤，但如果只多赚一点点，你就不愿意了。先把每次选择记下来。

从[下载页](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest)取 `pytrio-factor-agent.zip`，解压后进入根目录。下面两条命令只用标准库，Windows 可把 `python3` 换成 `py -3`。每题输入 A 或 B，按回车。100 基点是 1 个百分点，回撤值越小，说明这段回测里从高点跌得越少。

```sh
python3 -m quant_tutorial.style_lab --label my-choices.json
python3 -m quant_tutorial.style_lab --test-label my-check.json
```

第一份有 **24 对公式**，其中两对的回测数字完全一样，模型看到的也是同一道题。程序沿用你上次的选择，所以只需亲手选 23 次。第二份是你对 **20 道新题** 的选择，自己留着批卷。先选完再看模型答案。训练脚本只读第一份，第二份只在本地核对。两份文件都不要提交到公开仓库。想重新做一遍，请换文件名。

### 先预检，再提交训练

按[复现指南 D](REPRODUCE.md#d-用自己的账号从头训练)安装依赖、准备分词器，拿到自己第二篇训练出的 `checkpoint.json`。在根目录的同一虚拟环境执行：

```sh
python -m quant_tutorial.style_run --labels my-choices.json --baseline \
  --checkpoint reproduce/feedback_rl/work/my-train/checkpoint.json
```

预检会列出模型、步数和用量估算，不调用付费服务。确认 PyTRIO 和 SwanLab 凭证已配置，再加 `--execute`。**下面的训练和在线采样会计费。** `--baseline` 表示同时保留更新前的回答。输出目录要是新的。

```sh
python -m quant_tutorial.style_run --labels my-choices.json --baseline \
  --checkpoint reproduce/feedback_rl/work/my-train/checkpoint.json \
  --output work/my-style --execute
```

### 查一查，它和你选得一样吗？

```sh
python -m quant_tutorial.style_lab --compare work/my-style --test-label my-check.json
```

看两行数字。第一项是 20 对里你们选中同一个方案的次数，只算原顺序。第二项是模型在换位后仍坚持原选择的次数。你可以直接翻 `work/my-style/personal.jsonl` 查分歧题。下一次想继续练，云端权重位置在 `work/my-style/checkpoint.json` 的 `state`，推理用 `after`。

这次的两位模拟研究者各自只坚持一种偏好。你自己的选择可能更复杂，所以别把作者的命中数当成自己的及格线。

## 复现文章里的两份模拟偏好

只想用自己的选择，不需要运行这一节。下面两条都计费。两次 `--checkpoint` 必须相同；如果把低回撤版再接着训成高超额版，实验就变了。

```sh
python -m quant_tutorial.style_run --style drawdown --baseline --execute \
  --checkpoint reproduce/feedback_rl/work/my-train/checkpoint.json --output work/my-drawdown
python -m quant_tutorial.style_run --style return --execute \
  --checkpoint reproduce/feedback_rl/work/my-train/checkpoint.json --output work/my-return
```

对比两个输出目录下的 `report.json`。`after/drawdown_conflict` 和 `after/return_conflict` 分别数两难题里选低回撤、高超额的次数。`after/consistent` 统计同一题换位前后坚持同一方案的对数。两次重训不保证逐字复现。

[SwanLab 低回撤版](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/ca1miv2q) · [高超额版](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/dibum6qv) · [费用明细](COMPLETE_TUTORIAL.md#三篇一起跑怎么算钱) · [旧版固定验收标准实验](https://github.com/Hansa-One/pytrio-factor-agent/blob/v1.4.0/PART_3_REVISION_TRAIN.md)

## 后续探索方向

下一轮可以把你最犹豫的几对单独收起来。等累积了更多不同年份的选择，再让新旧存档各答一次。我们想检验的，是模型能不能逐渐摸到你愿意为多一点收益承担多少回撤的那条线。
