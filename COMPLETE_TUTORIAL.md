# 把回测工具交给 27B，它会自己改因子吗？｜PyTRIO 量化实战

**总集篇** · [第一篇：写对公式](reproduce/alpha101_sft/README.md) · [第二篇：根据回测修改](reproduce/feedback_rl/README.md) · [第三篇：判断是否换式](PART_3_REVISION_TRAIN.md) · [下载代码与实验记录](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest)

一只股票今天的成交量是昨天的两倍。你会把它放进明天的候选池吗？

我想试一个最朴素的办法：每周从 30 只股票里挑出放量最明显的 5 只，等权买入。要是连 30 只一起买都跑不赢，下一步该怎么改？

我原以为，27B 会把「跟昨天比」改成「跟过去五天比」。它给出的一个答案却是：**同样是放量，优先挑股价跌下来的。**

这句话是从它写的公式里读出来的。我们没告诉它要看股价回落。2023 年 10–11 月的回测里，原式跑输同池等权 7.65 个百分点，改式反而跑赢 4.10 个百分点。按原始数值算，这一改，差了 **11.74 个百分点**。

那以后每次都听它的？换一段行情，连模型自己都不这么想。

当时是这道历史题：只看 2026 年 2–3 月，原式跑赢股票池基准 1.46 个百分点，新式跑赢 4.54 个百分点。问它要不要换，它只回了一行：

```json
{"action":"insufficient_evidence"}
```

按事先约定，证据不足就保留原式。等到打开 4 月行情，原式跑赢基准 4.02 个百分点，改式只跑赢 1.13 个百分点。这次没换，组合多保住了 **2.89 个百分点**。

看到这里，我最想写的一句话是：「我们终于把 27B 教会了。」

幸好，训练前的权重还在。我们把同一道题原封不动地发了过去。

**它也没换。**

于是这篇教程多了一个任务。除了带你用 PyTRIO 把 `Qwen/Qwen3.8-27B` 从写公式一路训到自己动手改，我们还要弄清楚：哪些本事是练出来的，哪些它本来就会？

![27B 三次训练的权重流向：完整 state 继续训练，sampler 分别评测](figures/pipeline.svg)

<details>
<summary>展开三个训练阶段的任务与验收标准</summary>

| 研究中最容易出错的地方 | 怎么训练 | 怎么验收 |
|---|---|---|
| 假设说的是开盘价，公式却用了收盘价 | 用正确公式做监督微调 | 在未见过的运算组合上比较实际数值 |
| 原式跑输，下一步只会换个天数吗？ | 按最终提交的回测成绩给多轮动作分配奖励 | 看逐轮提案，再比较更新前后的最终提交 |
| 自己写的新式分数更高，就一定该换吗？ | 用历史配对结果监督接受、保留和暂缓三种判断 | 对照一直用原式、追可见最高分、更新前模型三种做法 |

</details>

## 想亲手训一个，得准备几张显卡？

这次我们在本地一张也没用。笔记本负责跑 Python、算因子、做回测。把训练样本发给 [PyTRIO](https://pytrio.com/)，27B 的计算和权重存储都在远端完成。

如果你想先试一轮，建议从**教模型写对公式**开始。我们拿 288 道题给 Qwen3.8-27B 做了一轮 LoRA 微调。18 步的日志耗时加起来约 2 分钟，按公开单价估算，**这一轮的训练费约 1.19 元**。

> 这笔钱只算第一篇的训练。把[逐步日志](reproduce/alpha101_sft/examples/alpha-sft-27b-e1-run/steps.jsonl)里的 64,407 个输入 token 按 [PyTRIO 弹性训练标价](https://pytrio.com/home/pricing)每百万 18.53 元折算，约为 1.19 元。不是实扣账单，不含在线采样、盲测和后两篇。耗时也只加总训练步，不含环境准备和排队。

[直接去第一篇做训练预检](reproduce/alpha101_sft/README.md#先预检再决定是否训练)，可以先看到自己这批题的用量。要是你更好奇它到底改了哪几条公式，先跑下面这条命令。

## 先跑起来，看看 27B 交了什么卷

解压后，进入能看见 `quant_tutorial/` 的那一层目录，打开终端。先别装 PyTRIO，连 `pip install` 都用不上。

```sh
python3 -m quant_tutorial.revision_decision_report
```

先看输出的最后一行：

```text
final    n=4  active=+3.515 pp  gain=+2.146 pp  W/T/L=3/1/0
```

这行里藏着两个问题。

- **`active`：比把钱平分给股票池里的每只股票，好多少？** 平均多 3.515 个百分点。
- **`gain`：比什么都不改、一直用原式，好多少？** 平均多 2.146 个百分点。

`pp` 是百分点。我们事先选了五个历史窗口，有一个缺少开盘估值，没法出题。剩下四次，模型换了三次，三次都赢过原式；另一次就是开篇那场平局，所以显示 `3/1/0`。

刚才这条命令读的是保存下来的回答和成绩。要亲自从日线开始挑股票、算手续费、核对每笔收益，去[第三篇第 6 节](PART_3_REVISION_TRAIN.md#6-从原始日线复算)。

想自己重绘图表？在总集篇根目录运行 `python3 plot_series.py`，用归档数据重绘系列新增的 12 张 SVG。第一篇原有的训练曲线、盲测对照和秋季回测图另用 `python3 reproduce/alpha101_sft/plot_results.py` 重绘。两个脚本都只需标准库，不访问模型或行情服务。[绘图源码](plot_series.py)

## 一、先给 27B 出一道有标准答案的题

假如我请你把下面这句话翻译成公式：

> 今天的开盘价，是五个交易日前结束的三日平均开盘价的多少倍？算完以后，给今天的股票排个名。

假设今天是周一。中间没碰上假期，往前数五个交易日是上周一。你拿上上周四、上上周五、上周一这三天的开盘价求平均，做分母。再看基座模型交的答案：

```text
rank(open / ts_mean(delay(close, 5), 3))
```

模型把分母里的 `open` 写成了 `close`。假如这条公式恰好跑输了，你可能会放弃研究开盘价。可从头到尾，你根本没测过那个假设。

### 这类错题，刷 288 道管用吗？

我们用类 Alpha101 风格的受限语言。字段是 `open`、`close`、`volume`、`amount`；`delay` 取历史值，`ts_mean` 和 `ts_std_dev` 沿时间轴滚动计算，`rank` 比较同一天的不同股票。模型输出 JSON，本地解析器检查字段、算子和窗口，不执行模型写的 Python。

第一篇用 288 条“中文意图 → 公式”做一轮 LoRA SFT。`Qwen/Qwen3.8-27B`，rank 16，训练 attention 和 MLP，不训练输出头；每批 16 条，共 18 步，学习率 `1e-4`。只监督 assistant 的 JSON 和结束符。上面那道题，训练后模型交的是：

```json
{"expression":"rank(open/ts_mean(delay(open,5),3)-1)"}
```

多出的 `-1` 不改变截面排序。我们在固定数据面板上比较数值和缺失位置，而不是要求字符串一致。[这道题的配对记录](reproduce/alpha101_sft/examples/blind-27b-base-e1/paired.jsonl)中，ID 是 `6d50a5a73ef263c929df`。

![144 道题上，严格判分和仅去围栏判分的结果](reproduce/alpha101_sft/figures/blind_strict_vs_strip_fence.svg)

<details>
<summary>展开两种评分口径的正确题数</summary>

| 144 道留出的组合题 | 基座 | SFT 第 18 步 |
|---|---:|---:|
| 原答可直接使用且数值正确 | 33/144 | 139/144 |
| 允许去掉外围 Markdown 围栏再判 | 129/144 | 139/144 |

</details>

基座在两种口径下分别答对 33 题和 129 题。相差的 96 份答案只要去掉围栏就能用。假如只看严格正确率，很容易把格式改善当成公式能力的提升。再看六个留出的运算组合族：历史均值倍数排名多答对 15 题，波动率排名差少答对 5 题，其他四族不变。所谓净增 10 题，里面藏着一类明确的退步。

[第一篇完整教程](reproduce/alpha101_sft/README.md) · [SwanLab 训练曲线](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/wt6r2fb1) · [盲测指标](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/1j3508jm)

## 二、把标准答案收起来，给它三次回测机会

现在撤掉人的研究假设。我们只告诉模型能用哪些字段、怎么算分、最多能试几次。开篇那条原式就在这一步出现了。2023 年秋季评测中，完成一步策略更新的模型自己提出按放量幅度选股：

```json
{"action":"evaluate","expression":"rank(volume/delay(volume,1)-1)"}
```

`volume/delay(volume,1)-1` 是今天比昨天放量多少，`rank` 把股票按这个增幅排序。工具把这条公式记作 `E1`，返回 9 月的汇总反馈，包括净超额、换手和覆盖率。**这一阶段模型还看不到分周成绩。** E1 跑输 2.08 pp。种子 101 的下一条提案是：

```json
{"action":"evaluate","expression":"rank(delay(close,1)/close-1)*rank(volume/delay(volume,1)-1)"}
```

右边还是放量排名，左边新增了价格反转排名。价格回落越多，左边得分越高。两项相乘就偏向放量且下跌的股票。模型给自己加了一个筛选条件，工具把它记作 `E2`，9 月跑赢 3.93 pp。总共能试三次，模型没用完名额，直接提交：

```json
{"action":"submit","id":"E2"}
```

这两条公式谁在 10–11 月表现更好？我们先把成绩留在一边，退回到训练时。训练用的是 **2022 年**，和上面的评测相隔一年。模型只能看到 9 月反馈，训练器等它提交后才打开 10–11 月行情，给整条轨迹打分。下文把这段模型作答时看不到的行情称为**持出期**。

### 要是四次都输了，模型跟谁学？

从第一篇最后的完整 state 恢复权重，用种子 17–20 各采一条。有效提交的奖励是持出净超额，截在 `[-0.5, 0.5]`；无效提交给 `-1`，行情不可估值则停止更新。本轮四条都有效且没有触发裁剪。

![同题四条奖励均为负，减去组内均值之后三正一负](reproduce/feedback_rl/figures/advantages.svg)

<details>
<summary>展开四条奖励与优势</summary>

| 种子 | 奖励 | 减去组内均值后的优势 |
|---|---:|---:|
| 17 | −0.03678 | +0.00155 |
| 18 | −0.06724 | −0.02890 |
| 19 | −0.01253 | +0.02580 |
| 20 | −0.03678 | +0.00155 |

</details>

种子 19 跑输了基准，但它是组内表现最好的轨迹。模型能从相对差异中学习。若四个奖励完全相同，就跳过更新。我们用 PyTRIO 的 `importance_sampling`，对模型生成的动作保留采样时的 logprob 和这条轨迹的优势；工具返回的行情和提示也在上下文里，但目标、旧 logprob 和优势都置零。四条轨迹合起来只调用一次优化器，不是四步。

[采样和掩码实现](reproduce/feedback_rl/rollout.py) · [奖励与优势原值](reproduce/feedback_rl/results/train/group.json) · [SwanLab 一步训练](https://swanlab.cn/@pescn/pytrio-feedback-rl/runs/uy73dnlo)

### 现在可以拆开那两个月的成绩单了

换到 2023 年秋季，9 月反馈，10–11 月评分。第二篇更新后，四次研究都从同一条放量因子开始，后续选择不同。下表每一行都能在[原始动作](reproduce/feedback_rl/results/eval/trajectories.jsonl)里按 `arm=trained` 和 `seed` 找到。

| 种子 | 修改及提交 | 持出净超额 | 相对原式 |
|---|---|---:|---:|
| 101、102 | 加入一日价格反转排名，提交乘积 | +4.097 pp | +11.744 pp |
| 103 | 平滑放量幅度，提交五日均值版本 | −6.148 pp | +1.499 pp |
| 104 | 尝试成交额与前一日价差，选回原式 | −7.647 pp | 0 pp |

种子 104 试过新方向又选回 E1，恰好给我们留下原式的同窗成绩。101 和 102 交了同一条公式，只算一种发现。103 最值得细看：它把落后基准的幅度缩小了 1.499 pp，但仍然落后基准 6.148 pp。**修改有价值，不等于修改后的因子已经值得用。**

再换一种比较方式：让第一篇、第二篇的权重各自从头研究，用相同的四个种子。平均持出净超额从 −5.013 pp 变为 −1.400 pp，配对差 +3.613 pp。这比较的是两套完整研究过程，包含首个提案的变化，不能当成固定原式的改进。另三个历史窗口里，两窗改善、一窗回落。[同题配对结果](reproduce/feedback_rl/results/eval/report.json) · [跨窗复评](reproduce/feedback_rl/results/cross-window/report.json) · [第二篇完整教程](reproduce/feedback_rl/README.md)

![2023 年秋季逐种子更新前后净超额配对，三个种子改善，一个回落](reproduce/feedback_rl/figures/seed_pairs.svg)

## 三、新版赢了回测，就一定要换吗？

第二篇允许模型提交任何有效候选。第三篇把“要不要替换”单独做成一项可以监督、可以复算的任务。原式记作 F0，改式记作 F1。对同一段时间、同一只股票池、同一套成本，计算：

```text
A(F) = 因子组合净收益 − 同池等权净收益
Δ    = A(F1) − A(F0)
G    = 接受时取 Δ；否则取 0
```

模型看到两条公式和可见期证据。历史训练样本的标签由后一期 Δ 决定：大于 +1 pp 就接受，小于 −1 pp 就保留，其余算证据不足。后两种动作实际都继续使用 F0。这样，我们既能数它答对了几题，也能算它替换原式后多拿到多少。

第三篇从第二篇的 `final_state` 接着训练。10 个训练对来自同一个季度三条早期中文公式轨迹，提案者是 4B，接受训练的是 27B。只监督动作 JSON 和结束符，一共 74 个目标 token，交叉熵更新一次。六道开发题的命中从 5/6 降到 4/6。唯一变化是接受了一次仅改善 0.083 pp 的修改。按门槛算错，按实际选择算微弱正增量。**不能靠这六题宣布微调成功。**

![六题中只有 r2023 的动作改变，更新后命中从五题降至四题](figures/dev_actions.svg)

### 让它先当研究员，再当评审

回到放量因子。这次直接让训练后的同一份 27B 权重扮演两个角色。提案时不给新公式范例，先依据 F0 的反馈改一次，再把第一次反馈也交给它。两次新提案中可见分较高的成为 F1。验收时重新开会话，只看两个公式及同期证据，做一次三选一。更新前的权重也判断这一对，作为对照。全部决定落盘后才打开持出月。

和第二篇不同，这次模型能看到分周结果。2025 年 8–9 月，原式跑输 2.95 pp，第一次修改跑输 13.38 pp。我们把这次失败也留在第二轮输入中。模型交出了下面的公式，在同一段可见行情里跑赢 13.27 pp：

```text
rank(amount/delay(amount,5)-1)-rank(close/delay(close,5)-1)
```

从“今天比昨天放量多少”改为“过去五日成交额增长的排名，减去价格涨幅的排名”。这次模型接受了修改。10 月原式净收益 2.869%，新式 8.203%，按未舍入值相减，改善 5.335 pp。再看开篇那次没有换式的决定：改式虽然在两个月里领先，却只赢了六周中的两周。我们能从原始记录里看到这个差异，模型没有解释理由，不能断言它根据周胜数作答。

![四窗同候选的对照：模型优于追可见最高分，微调前后的判断结果相同](figures/attribution.svg)

<details>
<summary>展开平均净超额和换式次数</summary>

| 四个可评分窗口等权 | 平均净超额 | 相对原式 | 换式次数 |
|---|---:|---:|---:|
| 一直用原式 | +1.369 pp | 0 pp | 0 |
| 用可见分最高的版本 | +2.792 pp | +1.423 pp | 4 |
| 第三篇更新前权重判断同一批改式 | +3.515 pp | +2.146 pp | 3 |
| 第三篇最终权重自己改、自己选 | +3.515 pp | +2.146 pp | 3 |

</details>

现在可以解释开篇那一行 `gain=+2.146 pp`。固定候选不变，只按眼前最高分换式，已经能比原式多 **1.423 pp**。再把选择权交给模型，多出 **0.723 pp**。这部分全部来自开篇那一次保留：`2.891 ÷ 4 ≈ 0.723`。

最后两根柱子为什么一样高？同样的四道选择题，更新前和更新后给出了完全相同的动作。**这套流程在四窗里改好了原式，但不能把改善归功于最后一步微调。** 两份模型没有各自从头生成候选，所以这里也没有测出最后一步对提案质量的影响。

五个窗口均事先登记。第四窗在 2025 年 11–12 月缺少有效开盘估值，没给模型出题，也没用零收益替代。其余四个持出月共 11 个完整周持有期。窗口等权平均，不是连续净值，也没有年化。

回测每周按近 20 日平均成交额取合格主板股票前 30 名。基准等权持有全部 30 只，策略等权持有因子得分前 5 只。双方都在下一交易日开盘换仓，每笔买卖按成交额扣 10 bp。后复权开盘价是回测参考价，遇上一字涨跌停也不保证能成交。

[第三篇：两次提案、逐窗成绩与训练代码](PART_3_REVISION_TRAIN.md) · [事前计划](examples/self-edit-v1/plan.json) · [全部决策](examples/self-edit-v1/decisions.json) · [持出裁判](examples/self-edit-v1/report.json)

[SwanLab 第三篇训练](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/fkpy1wl6) · [五窗自主研究评估](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/io92x5jc)。两个公开实验均为原始指标的归档重放。

## 四、想从头训一遍？先在笔记本上跑通回测

刚才的离线回放可以反复跑，不产生模型调用费。要是想让 27B 现场给你改一条新的公式，才需要把它接到 PyTRIO 上。模型的前向、反向和权重存储都在远端，你的电脑负责准备题目、跑回测、发请求。

第一次动手，建议先跑完下面的预检，再单独执行第一篇的 `train_epoch`。拿到自己的 `checkpoint.json`，就可以决定是否继续做多轮训练。带 `--execute` 的命令会产生费用，三阶段的完整费用还要看每次采样和训练的实际用量。

| 阶段 | 训练信号 | 更新 | 传给下一阶段的文件 |
|---|---|---:|---|
| 写公式 | 正确公式的 JSON 和 EOS | 18 | `checkpoint.json` 的 `state` 和同目录 `config.json` |
| 看反馈改式 | 最终提交的组内相对奖励 | 1 | `checkpoint.json` 的 `final_state` |
| 取舍改式 | 历史配对标签的 JSON 和 EOS | 1 | `checkpoint.json` 的 `initial_sampler` 与 `final_sampler` |

### 准备环境与数据，不训练

Linux、Python 3.12。在工程根目录运行，括号内的 `cd` 只在子 shell 生效。第一、二篇有各自的运行目录；第三篇从根目录执行。第一次下载需要联网，原始行情和模型权重不随包分发。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r reproduce/feedback_rl/requirements.txt
(
  cd reproduce/alpha101_sft
  python prepare_tokenizer.py
  python -m quant_tutorial.train_epoch --output work/sft-check
)
(
  cd reproduce/feedback_rl
  python prepare.py all
  python train.py
)
python reproduce/alpha101_sft/prepare_tokenizer.py
python -m quant_tutorial.revision_train
python -m quant_tutorial.cli prepare --cache work/revision-cache --output work/self-edit-v1 \
  --start 2024-11-01 --end 2026-04-30 --workers 6
python -m quant_tutorial.self_edit
```

前两篇分别预检 18 步的监督数据和一组多轮动作掩码；第三篇预检 10 对训练样本，再用本地行情和归档原答复算整套决策。行情只取[魔搭固定版日线](https://www.modelscope.cn/datasets/qusong0627/LightGBM_Alpha300)，不需要财报或行情账户。

### 执行三次训练和一次研究评估，会计费

通过环境注入 `PYTRIO_API_KEY`、`SWANLAB_API_KEY` 和 `SWANLAB_PROJ_NAME`。先确认各阶段预算。每条训练命令使用未创建的输出目录；前一阶段失败就停下核对，不要把同一步重新提交。下面在一个子 shell 中按顺序执行。

```sh
(
  set -eu
  cd reproduce/alpha101_sft
  python -m quant_tutorial.train_epoch --output work/my-epoch1 --execute
  SFT_STATE=$(python -c 'import json; print(json.load(open("work/my-epoch1/checkpoint.json"))["state"])')
  cd ../feedback_rl
  python train.py --execute --state "$SFT_STATE" \
    --state-config ../alpha101_sft/work/my-epoch1/config.json --output work/my-train
  cd ../..
  python -m quant_tutorial.revision_train --execute \
    --checkpoint reproduce/feedback_rl/work/my-train/checkpoint.json --output work/my-revision
  python -m quant_tutorial.self_edit --execute \
    --checkpoint work/my-revision/checkpoint.json --output work/my-research
)
```

第二篇若四条奖励都一样，会跳过更新；没有 `final_state` 就不能继续。第三篇训练后还会做六次开发采样，最后的研究评估只做推理，最多取得 20 条回答。固定种子不保证服务端逐字复现。别用作者的历史结果代替你自己的对照：打开 `work/my-research/report.json`，先看 `summary.final.mean_delta`，再比较 `initial` 和 `visible`，最后逐窗看 `rows` 中哪些决定贡献了差异。

### 留一道开放题：如果你只能再跑一次实验

如果你只改一件事，试着把最后一节的对照补全。在新窗口上，让更新前、更新后两份权重从同一个 F0 出发，各自改两次。把两组改式的来源隐藏起来，再让两份权重分别判断。全都提交之后，才算持出成绩。

先固定评审，看谁提的改式更好。再固定改式，看谁挑得更准。

我最想知道的，反倒是两份模型都说「不换」的时候，它们各自丢掉了什么。要是某个落选的版本后来赢了，下一堂课就有题目了。
