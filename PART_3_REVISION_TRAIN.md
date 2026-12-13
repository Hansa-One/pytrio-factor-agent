# 第三篇｜让 27B 自己改因子：什么时候值得换掉原式？

2025 年 8–9 月，给模型一个按放量程度选股的因子。它在这段回测里跑输同池等权 **2.95 个百分点**。模型改了一次，跑输 **13.38** 个百分点。把这次失败交还给它，它又写了一条公式，这次跑赢 **13.27** 个百分点。

现在你会换掉原式吗？先别看 10 月的行情。我们要把两个问题分开：**哪条改式值得拿来比较？有了这条改式，要不要用它？**

[第二篇](reproduce/feedback_rl/README.md)训练模型根据回测反馈继续提案。这一篇从第二篇的 27B 权重继续训练，让它比较原式与改式。然后用同一份训练后权重先提案、再做取舍。五个历史窗口中，四个可以评分，最终选择相对原式**三胜一平，平均多 2.146 个百分点**。把相同候选交给更新前的模型，四次选择都一样。前一个结果说明模型实际改出了更好的因子，后一个结果限制了我们能把功劳记给哪一步训练。

**先跑一遍。** 在工程根目录执行，Python 3.11+ 即可，不下载行情、不访问模型：

```sh
python3 -m quant_tutorial.revision_decision_report
```

它从第二篇原答取回起点，核对六道开发题，逐窗打印两次修改和最终决定，再从已归档的净收益复算五种策略。要从魔搭日线重新选股、计费和评分，跳到[第 6 节](#6-从原始日线复算)。[总集篇](COMPLETE_TUTORIAL.md)串起三次训练。

## 1. 把同一条原式交给模型改两次

原式 F0 来自[第二篇评测轨迹](reproduce/feedback_rl/results/eval/trajectories.jsonl)中 `arm=trained, seed=101` 的第一个提案。这个起点在第二篇更新后的四个种子中都出现过。这次每个窗口从同一个 F0 重新出发，不沿用上一窗的赢家。

```text
rank(volume/delay(volume,1)-1)
```

`delay(volume,1)` 是前一交易日成交量。比值减一得到放量幅度，`rank` 在当天的股票池里做截面百分位排名。得分越高越优先。开篇那一窗的[第一次原答](examples/self-edit-v1/call-09.json)是：

```json
{"action":"evaluate","expression":"rank(close/delay(close,5)-1)-rank(volume/delay(volume,5)-1)"}
```

它把原先的放量项放到减号右边：偏好五天涨幅靠前、成交量增幅靠后的股票。可见期净超额从 −2.95 降到 −13.38 个百分点。这次提案花掉一个名额。第二轮输入同时保留 F0、第一次提案，以及两者的分周表现、覆盖率和换手。模型的[第二次原答](examples/self-edit-v1/call-10.json)：

```json
{"action":"evaluate","expression":"rank(amount/delay(amount,5)-1)-rank(close/delay(close,5)-1)"}
```

窗口仍然是五天，选股依据却变了。`amount` 是成交额，`volume` 是成交量。新式偏好成交额增幅靠前、价格涨幅靠后的股票。**模型换了字段，还把价格从加分项改成了减分项。** 提案提示只列可用字段、运算符和约束，没给它这两个方向，也没塞入示例公式。完整英文提示见[事前计划](examples/self-edit-v1/plan.json)。

本地程序从两次有效改式中取可见期 `net_active` 较高者作为 F1，同分取先提出的那条。此时 F0 仍有资格胜出。模型重新开一个只看 F0、F1 和两份可见证据的会话，给出[决定](examples/self-edit-v1/call-12.json)：

```json
{"action":"accept_revision"}
```

锁定后再打开 10 月。原式净收益 **+2.869%**，改式 **+8.203%**，同池基准 **+5.224%**。原式虽然赚钱，却跑输基准；改式把相对基准的表现从 −2.355 提到 +2.979 个百分点。两式直接相减，这次修改值 **+5.335 个百分点**。当月只有两个完整持有期，别把它外推成年化收益。

## 2. 用什么分数教模型做取舍？

回测程序对两条公式采用同一把尺。每周最后一个交易日收盘后，在沪深主板中取近 20 个交易日量、额均完整且为正的股票，按这 20 日平均成交额取前 30 只。策略等权持有得分前 5 只，基准等权持有全部 30 只。下一交易日后复权开盘价入场，持有到下次周度调仓开盘。买、卖均按交易金额收 10 bp，计入首次买入、漂移后的调仓和期末清仓。只统计完整落在窗口内的持有期。

```text
净超额 A(F) = 整窗策略净收益 − 整窗同池等权净收益
改式增量 Δ = A(F1) − A(F0)
决策增量 G = A(实际选中的公式) − A(F0)
```

同一窗口的基准相同，所以 Δ 也等于两条策略净收益之差。先分别复合每周净收益再做差，不把周超额直接相加。`0.01` 表示 1 个百分点，下文简写为 pp。

给历史样本打标签时，可以看它**后一个窗口**的 Δ。模型作答时看不到这个数。1 pp 是本例设定的换式门槛，不是统计显著性检验。

| 历史裁判期 Δ | 训练目标 | 预测出这个动作时怎么做 |
|---|---|---|
| 大于 +1 pp | `accept_revision` | 换成 F1，G = Δ |
| 小于 −1 pp | `retain_original` | 保留 F0，G = 0 |
| 其余，含两个端点 | `insufficient_evidence` | 暂不换，G = 0 |

这就是分类命中与实际选择可以不同的原因。模型说“证据不足”，而改式事后明显更差，三分类算错，但组合仍正确地保留了原式。反过来，微弱正增量也可能对应一次错判。

### 做一条训练样本

看[训练输入](corpora/revision-accept-v1/train/messages.jsonl)第一行 `q2-2022-base-E2`。原式按一日涨幅排名，改式换成五日涨幅。2022-04-08 至 05-13，原式 −11.51 pp，改式 +11.79 pp，四个可见周改式全赢。若直接拿这段分数做标签，我们会教模型接受这次修改。

[独立裁判记录](corpora/revision-accept-v1/train/evaluator.jsonl)给出相反的答案：05-16 至 06-27，原式 −7.53 pp，改式 −13.57 pp，Δ 为 **−6.03 pp**。因此目标是 `{"action":"retain_original"}`。这是历史训练标签，不代表仅凭前四周就能可靠预测反转。

训练集从同一季度的三条旧轨迹各取首个有效候选作 F0，后续不同公式分别作 F1。共 10 对：接受 2、保留 6、证据不足 2。两个“证据不足”样本的 Δ 都恰好为零。早期提案来自 4B 的中文公式实验；这次训练和后面的自主研究都用 `Qwen/Qwen3.8-27B`，新提案使用类 Alpha101 风格公式。**十对公式只覆盖一个市场窗口**，且新旧公式语言不同。[语料清单与来源指纹](corpora/revision-accept-v1/manifest.json)

## 3. 在 PyTRIO 上更新一次

[训练器](quant_tutorial/revision_train.py)读取第二篇保存的完整 `final_state`，加载已有权重，使用新的优化器状态。别把只供推理的 `final_sampler` 当作训练起点。每条消息的 user 部分只有 `original`、`revision` 和 `visible`；两份 `visible` 各有 `net_active`、`coverage`、`turnover`、`periods`。裁判分数单独存放。模型只输出一个动作，不生成解释。

构造 `Datum` 时，最后一个提示 token 负责预测答案的第一个 token。假如把 `start` 写成 `len(prefix)`，监督就错开了一位。

```python
# prefix：包含 assistant 起始标记的提示；target：动作 JSON 加 EOS
model_input = prefix + target[:-1]
target_tokens = np.zeros(len(model_input), dtype=np.int32)
weights = np.zeros(len(model_input), dtype=np.float32)
start = len(prefix) - 1
target_tokens[start:] = target
weights[start:] = 1.0
datum = trio.Datum(
    model_input=trio.ModelInput.from_ints(model_input),
    loss_fn_inputs={"target_tokens": target_tokens, "weights": weights},
)
```

把十条 `datum` 放进同一批。我们已经手工右移，服务端用 `auto_shift=False`，只更新一次：

```python
trainer = service.create_training_client_from_state(state_uri)
fw = trainer.forward_backward(datums, loss_fn="cross_entropy", auto_shift=False).result()
op = trainer.optim_step(trio.AdamParams(learning_rate=1e-5, grad_clip_norm=1.0)).result()
```

实际输入 4,988 个 token，其中 74 个预测位置有监督，平均损失 0.395925。训练前后各保存一份 sampler，训练后还保存完整 state。[优化器确认事件](examples/revision-accept-27b-step1/events.jsonl) · [训练配置](examples/revision-accept-27b-step1/config.json) · [运行报告](examples/revision-accept-27b-step1/report.json)。[SwanLab 训练与开发题指标](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/fkpy1wl6)由原实验 `bqdgqz4z` 的归档同步，未重新训练。100 CNY 是这次训练的授权上限，不是账单；未取得实扣金额。

## 4. 固定候选，单独检查这一步训练

先不让模型改式，给它六对现成公式。更新前用第二篇最终权重的归档首答，更新后每题只答一次。三年秋季各两题，共用当年的原式；其中三题是补选的反例或边界题。2022 年秋季还被第二篇用来训练。这批题用于诊断，不是盲测。

| 六道开发题 | 三分类命中 | 接受 / 保留 / 证据不足 | 平均 G |
|---|---:|---:|---:|
| 更新前 | 5/6 | 1 / 2 / 3 | +1.084 pp |
| 更新后 | 4/6 | 2 / 2 / 2 | +1.098 pp |

[六题逐一对照](examples/revision-accept-27b-step1/paired.jsonl)里只有 `r2023` 改了答案。可见期 F1 领先 2.20 pp，持出期仅领先 0.083 pp。更新前答“证据不足”，更新后改成“接受”。这多拿的 0.083 pp 除以六，就是表中约 0.014 pp 的差异。按事先的门槛，它反而从答对变成答错。[更新后六条原答](examples/revision-accept-27b-step1/answers.jsonl)

## 5. 让训练后的模型自己提出改式，再决定换不换

六道题测的是判断现成候选的能力。开篇实验往前多走了一步：让第三篇最终 sampler 自己生成候选。我们在采样前固定了[五个窗口和比较规则](examples/self-edit-v1/plan.json)，每窗两个月可见、一个月持出，连续向前滚动三个月。每次只提供当窗可见证据。

1. 原式先回测。若连同池基准都不能完整估值，登记缺失，不给模型出题。
2. 最终权重依次提出两条新公式，第二次能看第一次的反馈。温度 0.4，种子 101、102。无效或重复提案也占名额；没有有效改式就保留原式。
3. 从有效改式中选出 F1。更新前、更新后两份权重看完全相同的配对证据，各用温度 0、种子 17 作答。只有明确接受才替换。程序选出挑战者，模型决定是否替换。
4. 全部[决定落盘](examples/self-edit-v1/decisions.json)后，才用持出行情分别计算 F0、F1。下表按未舍入值做差；缺失窗不填零。

| 可见期 → 持出月 | F0 持出净超额 | F1 持出净超额 | 最终动作 | G |
|---|---:|---:|---|---:|
| 2025-02～03 → 04 | +3.043 | +4.530 | 接受 | +1.486 |
| 2025-05～06 → 07 | +0.766 | +2.530 | 接受 | +1.764 |
| 2025-08～09 → 10 | −2.355 | +2.979 | 接受 | +5.335 |
| 2025-11～12 → 2026-01 | — | — | 可见期开盘价缺失或无效，未提案 | — |
| 2026-02～03 → 04 | +4.020 | +1.129 | 证据不足，保留 F0 | 0.000 |

**看最后一行。** 可见期 F0 为 +1.456 pp，F1 为 +4.541 pp，后者总分更高，但六个可见周里只赢了两周。模型[回答证据不足](examples/self-edit-v1/call-16.json)。到了 4 月，两式都跑赢基准，F0 多赢 **2.891 pp**。这说明在这一对公式、这一段行情里，保留原式更好；模型只给了动作，我们不知道它是否依据周胜数做决定。

| 同一批候选，同一批可评分窗口 | 换式次数 | 平均净超额 | 相对 F0 的平均 G |
|---|---:|---:|---:|
| 一直保留原式 | 0/4 | +1.369 pp | 0.000 pp |
| 一律换成 F1 | 4/4 | +2.792 pp | +1.423 pp |
| 谁的可见期分数高就用谁 | 4/4 | +2.792 pp | +1.423 pp |
| 更新前权重判断同一候选 | 3/4 | +3.515 pp | +2.146 pp |
| 更新后权重提案并判断 | 3/4 | +3.515 pp | +2.146 pp |

这四窗的 F1 在可见期都领先，所以两条简单换式规则恰好相同。模型比追最高分多出的 **0.723 pp** 全来自最后一窗没有换式。若单独拿掉贡献最大的 2025 年 10 月，余下三窗相对 F0 平均仍多 1.083 pp；这是敏感性检查，不改变主结果。

[SwanLab 五窗评估](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/io92x5jc)按窗口编号展示结果，第四窗不可估值。[公开指标原值](examples/self-edit-v1/public-swanlab.json) · [逐窗明细](examples/self-edit-v1/report.json)。主结果是四个短窗口等权平均，不是连续净值或年化收益。部分历史行情在旧实验中用过，未排除预训练接触；开盘价是参考价，一字日不保证成交。我们验证了**训练后的模型能提出并采用优于原式的修改**。没有验证第三篇这一步提升了判断能力，也没有把更新前权重独立生成的另一批公式拿来比较。

## 6. 从原始日线复算

从工程根目录运行。参考环境为 Linux、Python 3.12。先安装本地依赖，固定版本便于逐项比较浮点数和提示指纹：

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e . numpy==2.5.5 pandas==2.3.3 pyarrow==26.0.1
python -m quant_tutorial.cli prepare --cache work/revision-cache --output work/self-edit-v1 \
  --start 2024-11-01 --end 2026-04-30 --workers 6
python -m quant_tutorial.self_edit
```

首次联网从[魔搭固定数据集](https://www.modelscope.cn/datasets/qusong0627/LightGBM_Alpha300)取交易日历、后复权和未复权日线。前几个月供历史窗口预热。[回放器](quant_tutorial/self_edit.py)校验 727 个源对象的清单指纹，用归档的 16 条返回重放工具反馈，核对每次请求和锁定决定，重新评分。它不会连接 PyTRIO。16 条已保存响应合计输入 9,910、生成 317 个 token；中途超时后复用了前七条，未把可能未返回的请求算成已保存响应。

要从旧轨迹重建训练集，另跑下面几行。用一个不存在的输出目录，别覆盖随文语料。`diff` 没有输出即两份训练文件相同。

```sh
python -m quant_tutorial.cli prepare --cache work/revision-cache --output work/revision-train-2022 \
  --start 2022-03-01 --end 2022-06-27 --workers 6
python -m quant_tutorial.revision_training --output work/rebuilt-revision
diff -qr corpora/revision-accept-v1/train work/rebuilt-revision/train
```

## 7. 用自己的 PyTRIO 权重重做实验

下面先做预检。第一篇的分词器准备脚本在**工程根目录**执行，校验四个文件，不下载 27B 权重。预检使用归档语料和第二篇 checkpoint 记录，不请求远端更新。

```sh
python -m pip install -e '.[train]'
python reproduce/alpha101_sft/prepare_tokenizer.py
python -m quant_tutorial.revision_train
```

核对 `train_pairs=10`、`input_tokens=4988`、`supervised_tokens=74`、`training=false`。`archived_base_dev` 是作者归档成绩，不是你自己的模型成绩。

**以下两条命令会计费。** 按[总集篇的权重衔接步骤](COMPLETE_TUTORIAL.md)取得自己的第二篇 `checkpoint.json`。由环境注入 `PYTRIO_API_KEY`、`SWANLAB_API_KEY` 和 `SWANLAB_PROJ_NAME`。先完成上节行情准备，训练和采样各用独立输出目录。

```sh
python -m quant_tutorial.revision_train --execute \
  --checkpoint reproduce/feedback_rl/work/my-train/checkpoint.json --output work/my-revision
python -m quant_tutorial.self_edit --execute \
  --checkpoint work/my-revision/checkpoint.json --output work/my-research
```

第一条提交一次更新，再答六道开发题。中断先查 `checkpoint.json` 和 `events.jsonl`，若 `optimizer_result_uncertain` 为真，先核实服务端状态，不要重提。第二条只采样，五窗最多 20 次返回；检查自己运行的 `report.json`，对比 `final`、`initial`、`visible` 与 `retain`。固定种子不保证远端逐 token 重现。要复核文中数字，用第 6 节的离线回放。
