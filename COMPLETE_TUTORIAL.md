# 用 PyTRIO 训练一个会优化量化因子的 27B Agent｜总集篇

把“按今天比昨天放量多少来选股”交给模型。它写出的第一版是：

```text
rank(volume/delay(volume,1)-1)
```

这条公式在 2023 年秋季的持出期跑输同池等权 **7.65 个百分点**。模型看到的不是这个结果，而是此前 9 月的回测。它决定给放量加一个条件：价格还得出现回落。

```text
rank(delay(close,1)/close-1)*rank(volume/delay(volume,1)-1)
```

第二版在同一持出期跑赢基准 **4.10 个百分点**。这是一次真实的结构修改。两条式子都来自同一份训练后的 27B，第一条是它自己提出的，第二条是它读完反馈后的回答。我们没有把“加价格反转”写进指令。

一次成功还回答不了更难的问题：**换一段行情，模型能不能继续改？改坏了，它会把原式留下吗？** 我们把第一条公式固定下来，给同一条权重链上的最终模型五个后续窗口。在四个可以评分的窗口里，它三次换式、一次保留，平均比一直用原式多 **2.146 个百分点**。另一个窗口缺估值，未出题。下面从头搭出这套实验，区分模型做到了什么，以及哪一步训练的贡献有证据。

## 不用账号，先看模型实际交了什么

从解压后的工程根目录运行，Python 3.11+，只用标准库：

```sh
python3 -m quant_tutorial.revision_decision_report
```

输出按顺序给出第一篇的数值判分统计、第二篇四个种子的真实提交、第三篇六道判断题和五窗自主修改实验。最后一行 `final` 看三列：`active` 是相对股票池的净超额，`gain` 是相对原式的增量，`W/T/L` 是比原式好的、持平的和更差的窗口数。这是从归档复算，不是重新请求模型。要逐笔重跑行情，见[第三篇第 6 节](PART_3_REVISION_TRAIN.md#6-从原始日线复算)。

## 一、先让模型做对它想做的实验

假设你要按“今天开盘价相对于五个交易日前结束的三日平均开盘价”的倍数给股票排名。分母应取 `t−7`、`t−6`、`t−5` 三天的开盘价。基座给出的公式却是：

```text
rank(open / ts_mean(delay(close, 5), 3))
```

它把 `open` 偷换成了 `close`。公式合法，回测也会返回数字，但我们已经在检验另一个假设。先把这个错误拦在回测之前。

### 一次 SFT 教什么

我们用类 Alpha101 风格的受限语言。字段是 `open`、`close`、`volume`、`amount`；`delay` 取历史值，`ts_mean` 和 `ts_std_dev` 沿时间轴滚动计算，`rank` 比较同一天的不同股票。模型输出 JSON，本地解析器检查字段、算子和窗口，不执行模型写的 Python。

第一篇用 288 条“中文意图 → 公式”做一轮 LoRA SFT。`Qwen/Qwen3.8-27B`，rank 16，训练 attention 和 MLP，不训练输出头；每批 16 条，共 18 步，学习率 `1e-4`。只监督 assistant 的 JSON 和结束符。上面那道题，训练后模型交的是：

```json
{"expression":"rank(open/ts_mean(delay(open,5),3)-1)"}
```

多出的 `-1` 不改变截面排序。我们在固定数据面板上比较数值和缺失位置，而不是要求字符串一致。[这道题的配对记录](reproduce/alpha101_sft/examples/blind-27b-base-e1/paired.jsonl)中，ID 是 `6d50a5a73ef263c929df`。

| 144 道留出的组合题 | 基座 | SFT 第 18 步 |
|---|---:|---:|
| 原答可直接使用且数值正确 | 33/144 | 139/144 |
| 允许去掉外围 Markdown 围栏再判 | 129/144 | 139/144 |

两个口径都要看。严格口径改善很大，其中相当一部分是学会了按接口回答；放宽格式后仍多答对 10 题。144 题来自六个留出的组合族，衡量的是按规格写公式，不是收益。模型写对了一个假设，这个假设仍然可能很差。

[第一篇完整教程](reproduce/alpha101_sft/README.md) · [SwanLab 训练曲线](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/wt6r2fb1) · [盲测指标](https://swanlab.cn/@pescn/pytrio-alpha101-sft/runs/1j3508jm)

## 二、从写一条公式，到读完反馈再改一条

把任务从“按我的描述写”换成“你来提出因子”。每次模型只发一条请求，本地工具负责计算：

```json
{"action":"evaluate","expression":"rank(volume/delay(volume,1)-1)"}
```

工具发给候选一个 ID，例如 `E1`，返回可见期净超额、分周结果、换手和覆盖率。模型最多尝试三次，可以提前提交。交卷时只能选已经评过的 ID：

```json
{"action":"submit","id":"E2"}
```

在训练任务里，模型只能看 2022 年 9 月的反馈，提交以后，训练器才用 10–11 月的成绩给整条轨迹打分。如果把后两个月的成绩也塞进工具回包，模型只需要抄最高分，就能伪装成会研究。

### 四条轨迹全输给基准，为什么还可以训练？

从第一篇最后的完整 state 恢复权重，用种子 17–20 各采一条。有效提交的奖励是持出净超额，截在 `[-0.5, 0.5]`；无效提交给 `-1`，行情不可估值则停止更新。本轮四条都有效且没有触发裁剪。

| 种子 | 奖励 | 减去组内均值后的优势 |
|---|---:|---:|
| 17 | −0.03678 | +0.00155 |
| 18 | −0.06724 | −0.02890 |
| 19 | −0.01253 | +0.02580 |
| 20 | −0.03678 | +0.00155 |

种子 19 跑输了基准，但它是组内表现最好的轨迹。模型能从相对差异中学习。若四个奖励完全相同，就跳过更新。我们用 PyTRIO 的 `importance_sampling`，对模型生成的动作保留采样时的 logprob 和这条轨迹的优势；工具返回的行情和提示也在上下文里，但目标、旧 logprob 和优势都置零。四条轨迹合起来只调用一次优化器，不是四步。

[采样和掩码实现](reproduce/feedback_rl/rollout.py) · [奖励与优势原值](reproduce/feedback_rl/results/train/group.json) · [SwanLab 一步训练](https://swanlab.cn/@pescn/pytrio-feedback-rl/runs/uy73dnlo)

### 沿着开篇的放量因子追一遍

换到 2023 年秋季，9 月反馈，10–11 月评分。第二篇更新后，四次研究都从同一条放量因子开始，后续选择不同。下表每一行都能在[原始动作](reproduce/feedback_rl/results/eval/trajectories.jsonl)里按 `arm=trained` 和 `seed` 找到。

| 种子 | 修改及提交 | 持出净超额 | 相对原式 |
|---|---|---:|---:|
| 101、102 | 加入一日价格反转排名，提交乘积 | +4.097 pp | +11.744 pp |
| 103 | 平滑放量幅度，提交五日均值版本 | −6.148 pp | +1.499 pp |
| 104 | 尝试成交额与前一日价差，选回原式 | −7.647 pp | 0 pp |

`pp` 表示百分点。种子 104 实际提交了原式，所以能直接拿它的同窗成绩做对照。101、102 提交了同一条公式，只算一种发现。103 改好了原式，但仍然跑输基准。**“改得更好”和“值得使用”是两个不同的问题。**

再换一种比较方式：让第一篇、第二篇的权重各自从头研究，用相同的四个种子。平均持出净超额从 −5.013 pp 变为 −1.400 pp，配对差 +3.613 pp。这比较的是两套完整研究过程，包含首个提案的变化，不能当成固定原式的改进。另三个历史窗口里，两窗改善、一窗回落。[同题配对结果](reproduce/feedback_rl/results/eval/report.json) · [跨窗复评](reproduce/feedback_rl/results/cross-window/report.json) · [第二篇完整教程](reproduce/feedback_rl/README.md)

## 三、让模型对自己的修改投票

第二篇允许模型提交任何有效候选。第三篇把“要不要替换”单独做成一项可以监督、可以复算的任务。原式记作 F0，改式记作 F1。对同一段时间、同一只股票池、同一套成本，计算：

```text
A(F) = 因子组合净收益 − 同池等权净收益
Δ    = A(F1) − A(F0)
G    = 接受时取 Δ；否则取 0
```

模型看到两条公式和可见期证据。历史训练样本的标签由后一期 Δ 决定：大于 +1 pp 就接受，小于 −1 pp 就保留，其余算证据不足。后两种动作实际都继续使用 F0。这样，我们既能数它答对了几题，也能算它替换原式后多拿到多少。

第三篇从第二篇的 `final_state` 接着训练。10 个训练对来自同一个季度三条早期中文公式轨迹，提案者是 4B，接受训练的是 27B。只监督动作 JSON 和结束符，一共 74 个目标 token，交叉熵更新一次。六道开发题的命中从 5/6 降到 4/6。唯一变化是接受了一次仅改善 0.083 pp 的修改。按门槛算错，按实际选择算微弱正增量。**不能靠这六题宣布微调成功。**

### 改式不再由人提供

回到放量因子。这次直接让训练后的同一份 27B 权重扮演两个角色。提案时不给新公式范例，先依据 F0 的反馈改一次，再把第一次反馈也交给它。两次新提案中可见分较高的成为 F1。验收时重新开会话，只看两个公式及同期证据，做一次三选一。更新前的权重也判断这一对，作为对照。全部决定落盘后才打开持出月。

以 2025 年 10 月为例，最终入选的是：

```text
rank(amount/delay(amount,5)-1)-rank(close/delay(close,5)-1)
```

从“今天比昨天放量多少”改为“过去五日成交额增长的排名，减去价格涨幅的排名”。模型自行决定换字段、换方向。10 月原式净收益 2.869%，新式 8.203%，两者扣除相同基准后，相对改善 5.335 pp。换到 2026 年 4 月，改式虽然在前两个月领先，模型却答证据不足，保留原式。事后原式比改式高 2.891 pp。

| 四个可评分窗口等权 | 平均净超额 | 相对原式 | 换式次数 |
|---|---:|---:|---:|
| 一直用原式 | +1.369 pp | 0 pp | 0 |
| 用可见分最高的版本 | +2.792 pp | +1.423 pp | 4 |
| 第三篇更新前权重判断同一批改式 | +3.515 pp | +2.146 pp | 3 |
| 第三篇最终权重自己改、自己选 | +3.515 pp | +2.146 pp | 3 |

这里有三笔不同的账。**+2.146 pp** 是整套研究流程相对原式的改善；**+0.723 pp** 是相比只看可见最高分的改善，来自一次没有换式；**0 pp** 是第三篇这一步更新在同一批改式上的额外选择收益。我们没有让两份模型各自生成整批新提案再比较，所以最后一个数字只回答“同题谁选得好”。

五个窗口均事先登记。2025 年 11–12 月反馈期出现缺失或无效的开盘估值，该窗没有提案，也没有用零收益替代。其余四窗只有 11 个完整周持有期。股票池按每周近 20 日平均成交额取合格主板股票前 30 名，策略等权选 5 只，下一交易日开盘换仓，双方每笔交易按 10 bp 扣费。原始日线存在一字日，后复权开盘价只能做参考，不能当成实盘成交。所有结果都是历史样本内的描述，不是未来盈利保证。

[第三篇：两次提案、逐窗成绩与训练代码](PART_3_REVISION_TRAIN.md) · [事前计划](examples/self-edit-v1/plan.json) · [全部决策](examples/self-edit-v1/decisions.json) · [持出裁判](examples/self-edit-v1/report.json)

[SwanLab 第三篇训练](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/fkpy1wl6) · [五窗自主研究评估](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/io92x5jc)。两个公开实验均为原始指标的归档重放。

## 四、在自己的账号上从头跑

只想查数字，运行开头的命令即可。要研究同一套工具怎样改变模型行为，按下面的顺序接力。三个阶段都用 `Qwen/Qwen3.8-27B`，但目标不同，不要横向比较三次 loss 的大小。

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

如果你要继续研究，先冻结新的原式、窗口、预算和评价标准，再打开下一批行情。**把主动修改的价值和最后一步训练的价值分开测**，下一次实验才能告诉你，应该改进提案，还是改进验收。
