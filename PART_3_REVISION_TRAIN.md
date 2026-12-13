# 第三篇｜新因子分数更高，27B 为什么没换？

[总集篇：从写公式到自主优化因子](COMPLETE_TUTORIAL.md) · [第一篇：写对公式](reproduce/alpha101_sft/README.md) · [第二篇：根据回测修改](reproduce/feedback_rl/README.md) · **第三篇：判断是否换式**

这篇先不写代码。你坐研究员的位置，27B 给你打下手。

你交给它一条按放量幅度选股的公式，它试了两次，我们把两条改式里回测得分更高的那条留下来。这样的实验我们做了好几轮。先抽两张成绩单，**下个月只能用一个版本，你留原式，还是换新的？**

两张成绩单里的原式 F0 完全相同，改式 F1 由模型在各自的窗口里提出。分数是相对同池等权基准的净超额，`pp` 表示百分点。

| 回测区间 | 原式 F0 | 改式 F1 | F1 有几周胜过 F0？ |
|---|---:|---:|---:|
| 2025 年 8–9 月 | −2.95 pp | +13.27 pp | 5/8 |
| 2026 年 2–3 月 | +1.46 pp | +4.54 pp | 2/6 |

第一张从跑输到跑赢，换起来不太纠结。第二张就有意思了：总分从 1.46 涨到 4.54，六周里却有四周输给原式。先记下你的选择，别急着翻答案。

<details>
<summary>揭晓：27B 选了什么？下一个月谁赢了？</summary>

- **第一行，接受。** 2025 年 10 月，改式比原式多赚 5.335 pp。
- **第二行，证据不足，保留原式。** 2026 年 4 月，两式都跑赢基准，原式却比改式多赚 2.891 pp。

模型只返回动作。周胜数是我们从分周成绩算出的线索，不能据此断言模型按周胜数决策。

</details>

如果你也选了第一张换、第二张留，恭喜，你和 27B 打了个平手。接下来有个更难猜的问题：**把我们最后那一步微调撤掉，模型会改主意吗？**

我们给微调前后的两份权重出了同一套题。讲到第 4 节，你会看到一份颇为尴尬的成绩单。

从[完整复现包](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest)解压后的根目录执行，Python 3.11+ 即可，不下载行情、不访问模型：

```sh
python3 -m quant_tutorial.revision_decision_report
```

翻到输出里的 `2025-08-01`，找一下 **−13.377 pp**。刚才那张漂亮的成绩单上可没它。这是模型第一次动手改的结果。

想看看它怎么把局面扳回来的，接着往下读。想自己从魔搭日线重算，跳到[第 6 节](#6-从原始日线复算)。

## 1. 第一版改得更差，第二版改了什么？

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

## 2. 给自己的改式打分，跟谁比才算赢？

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

回到开篇第二行。改式事后落后 2.891 pp，按标签应该答“保留原式”。模型答的是“证据不足”，**判题时算错，执行时却没有换错**。反过来，接受一个只多赚 0.1 pp 的改式，结果略有改善，按这套阈值也算错。所以我们同时报告三分类命中数和决策增量 G。

### 自己动手标一题：四周全赢，你给什么标签？

![历史持出期只构造监督标签，模型只能看到可见期证据](figures/decision_flow.svg)

看[训练输入](corpora/revision-accept-v1/train/messages.jsonl)第一行 `q2-2022-base-E2`。原式按一日涨幅排名，改式换成五日涨幅。2022-04-08 至 05-13，原式 −11.51 pp，改式 +11.79 pp，四个可见周改式全赢。若直接拿这段分数做标签，我们会教模型接受这次修改。

[独立裁判记录](corpora/revision-accept-v1/train/evaluator.jsonl)给出相反的答案：05-16 至 06-27，原式 −7.53 pp，改式 −13.57 pp，Δ 为 **−6.03 pp**。因此目标是 `{"action":"retain_original"}`。这是历史训练标签，不代表仅凭前四周就能可靠预测反转。

训练集从同一季度的三条旧轨迹各取首个有效候选作 F0，后续不同公式分别作 F1。共 10 对：接受 2、保留 6、证据不足 2。两个“证据不足”样本的 Δ 都恰好为零。早期提案来自 4B 的中文公式实验；这次训练和后面的自主研究都用 `Qwen/Qwen3.8-27B`，新提案使用类 Alpha101 风格公式。**十对公式只覆盖一个市场窗口**，且新旧公式语言不同。[语料清单与来源指纹](corpora/revision-accept-v1/manifest.json)

## 3. 十道题、74 个监督位置，够不够教它做选择？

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

实际输入 4,988 个 token，其中 74 个预测位置有监督，平均损失 0.395925。训练前后各保存一份 sampler，训练后还保存完整 state。[优化器确认事件](examples/revision-accept-27b-step1/events.jsonl) · [训练配置](examples/revision-accept-27b-step1/config.json) · [运行报告](examples/revision-accept-27b-step1/report.json)。[SwanLab 训练与开发题指标](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/fkpy1wl6)由原实验 `bqdgqz4z` 的归档同步，未重新训练。

<details>
<summary>这一小步训练花了多少钱？</summary>

接着第二篇的权重，单步训练和六次开发采样约 0.10 元；再让模型在五个窗口里自己改、自己选，归档的 16 次采样约 0.04 元。两项合计约 **0.14 元**。前两篇已经训好的权重可以接着用，不用从头付三遍训练费。

</details>

## 4. 微调了一步，怎么还少答对一题？

先不让模型改式，给它六对现成公式。更新前用第二篇最终权重的归档首答，更新后每题只答一次。三年秋季各两题，共用当年的原式；其中三题是补选的反例或边界题。2022 年秋季还被第二篇用来训练。这批题用于诊断，不是盲测。

![六题中只有 r2023 的动作改变，更新后命中从五题降至四题](figures/dev_actions.svg)

<details>
<summary>展开动作分布和实际决策增量</summary>

| 六道开发题 | 三分类命中 | 接受 / 保留 / 证据不足 | 平均 G |
|---|---:|---:|---:|
| 更新前 | 5/6 | 1 / 2 / 3 | +1.084 pp |
| 更新后 | 4/6 | 2 / 2 / 2 | +1.098 pp |

</details>

[六题逐一对照](examples/revision-accept-27b-step1/paired.jsonl)里只有 `r2023` 改了答案。可见期 F1 领先 2.20 pp，持出期仅领先 0.083 pp。更新前答“证据不足”，更新后改成“接受”。把多拿的 0.083 pp 除以六，平均决策增量只提高了约 0.014 pp。按事先的门槛，它反而从答对变成答错。[更新后六条原答](examples/revision-accept-27b-step1/answers.jsonl)

## 5. 收走现成的候选，让模型自己出题、自己选

六道题测的是判断现成候选的能力。开篇实验往前多走了一步：让第三篇最终 sampler 自己生成候选。我们在采样前固定了[五个窗口和比较规则](examples/self-edit-v1/plan.json)，每窗两个月可见、一个月持出，连续向前滚动三个月。每次只提供当窗可见证据。

1. 原式先回测。若连同池基准都不能完整估值，登记缺失，不给模型出题。
2. 最终权重依次提出两条新公式，第二次能看第一次的反馈。温度 0.4，种子 101、102。无效或重复提案也占名额；没有有效改式就保留原式。
3. 从有效改式中选出 F1。更新前、更新后两份权重看完全相同的配对证据，各用温度 0、种子 17 作答。只有明确接受才替换。程序选出挑战者，模型决定是否替换。
4. 全部[决定落盘](examples/self-edit-v1/decisions.json)后，才用持出行情分别计算 F0、F1。图中按未舍入值做差；缺失窗不填零。

![五个持出月，三次换式胜过原式，一次保留原式，一窗不可估值](figures/window_gains.svg)

<details>
<summary>展开原式、改式与实际决策的逐窗成绩</summary>

| 可见期 → 持出月 | F0 持出净超额 | F1 持出净超额 | 最终动作 | G |
|---|---:|---:|---|---:|
| 2025-02～03 → 04 | +3.043 | +4.530 | 接受 | +1.486 |
| 2025-05～06 → 07 | +0.766 | +2.530 | 接受 | +1.764 |
| 2025-08～09 → 10 | −2.355 | +2.979 | 接受 | +5.335 |
| 2025-11～12 → 2026-01 | — | — | 可见期开盘价缺失或无效，未提案 | — |
| 2026-02～03 → 04 | +4.020 | +1.129 | 证据不足，保留 F0 | 0.000 |

</details>

### 回到开篇：那六周里，到底发生了什么？

开篇第二行，模型把单日放量改成了下面的公式。它奖励近五日平均涨幅，扣掉当日相对昨日的成交量倍数，再做截面排名。末尾的常数不改变排名。[模型原答](examples/self-edit-v1/call-14.json)

```text
rank(ts_mean(close/delay(close,1)-1,5)-volume/delay(volume,1)-1)
```

把 2026 年 2–3 月的周成绩摊开，就看得出为什么这道题有分歧。下图把每周 F1 的净超额减去 F0 的净超额。柱子在零线上方，表示改式当周胜出；展开图下的明细，可以看两式各自的成绩。

![2026 年 2–3 月改式仅两周占优，第二周的优势最大](figures/weekly_differences.svg)

<details>
<summary>展开六周原始分数和整窗净超额</summary>

| 公式 | 第 1 周 | 第 2 周 | 第 3 周 | 第 4 周 | 第 5 周 | 第 6 周 | 整窗净超额 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F0 | +3.41 | −4.54 | −2.14 | +4.03 | −1.48 | +2.63 | +1.46 |
| F1 | −0.51 | +3.86 | +0.45 | +3.83 | −1.76 | −0.62 | +4.54 |

</details>

第 2 周，F1 一周就领先约 8.40 pp，足以抵消它在其他几周的劣势。只看整窗分数，你看不到领先有多集中。模型[回答证据不足](examples/self-edit-v1/call-16.json)，保留了 F0。到 4 月，原式多赢 **2.891 pp**。这是同一模型在另一段行情里作出的不同选择，不是一条“少于半数周获胜就拒绝”的程序规则。

### 如果只写一行 `max()`，会输给模型吗？

![四窗同候选的对照：模型优于追可见最高分，微调前后的判断结果相同](figures/attribution.svg)

<details>
<summary>展开五种选择规则的精确读数</summary>

| 同一批候选，同一批可评分窗口 | 换式次数 | 平均净超额 | 相对 F0 的平均 G |
|---|---:|---:|---:|
| 一直保留原式 | 0/4 | +1.369 pp | 0.000 pp |
| 一律换成 F1 | 4/4 | +2.792 pp | +1.423 pp |
| 谁的可见期分数高就用谁 | 4/4 | +2.792 pp | +1.423 pp |
| 更新前权重判断同一候选 | 3/4 | +3.515 pp | +2.146 pp |
| 更新后权重提案并判断 | 3/4 | +3.515 pp | +2.146 pp |

</details>

四窗的 F1 在可见期都领先，所以“一律替换”和“选可见期最高分”给出相同结果。模型比追最高分多出的 **0.723 pp**，全来自最后一窗没有换式。若单独拿掉贡献最大的 2025 年 10 月，余下三窗相对 F0 平均仍多 1.083 pp；这是事后检查，不改变主结果。

还记得开篇第二个问题吗？把最后一步微调撤掉，模型会改主意吗？

**四次都没改。** 看最后两根柱子，连高度都一样。模型确实找到了值得用的改式，但这一步更新没有给同一批候选带来额外的选择收益。至于它有没有让模型更会提案，得让更新前后的权重各自从头改一遍，才能回答。

四个持出月合计只有 11 个完整周持有期，按窗口等权平均，不能当成连续净值或年化收益。部分行情在旧实验中用过，也无法排除预训练接触。开盘价是参考价，一字涨跌停时不保证成交。

[逐窗明细](examples/self-edit-v1/report.json) · [SwanLab 五窗评估](https://swanlab.cn/@pescn/pytrio-factor-agent/runs/io92x5jc) · [公开指标原值](examples/self-edit-v1/public-swanlab.json)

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

**下面两条命令合计约 0.14 元，已经算在三篇主线的 1.43 元里。** 加上第一篇双模型盲测和第二篇四种子配对评测，整套约 **1.86 元**。这是按 [PyTRIO 标价](https://pytrio.com/home/pricing)与已归档用量估算的模型费用，不是实扣金额。[三篇费用明细](COMPLETE_TUTORIAL.md#三篇一起跑怎么算钱)

按[总集篇的权重衔接步骤](COMPLETE_TUTORIAL.md)取得自己的第二篇 `checkpoint.json`。由环境注入 `PYTRIO_API_KEY`、`SWANLAB_API_KEY` 和 `SWANLAB_PROJ_NAME`。先完成上节行情准备，训练和采样各用独立输出目录。

```sh
python -m quant_tutorial.revision_train --execute \
  --checkpoint reproduce/feedback_rl/work/my-train/checkpoint.json --output work/my-revision
python -m quant_tutorial.self_edit --execute \
  --checkpoint work/my-revision/checkpoint.json --output work/my-research
```

第一条提交一次更新，再答六道开发题。中断先查 `checkpoint.json` 和 `events.jsonl`，若 `optimizer_result_uncertain` 为真，先核实服务端状态，不要重提。第二条只采样，五窗最多 20 次返回；检查自己运行的 `report.json`，对比 `final`、`initial`、`visible` 与 `retain`。固定种子不保证远端逐 token 重现。要复核文中数字，用第 6 节的离线回放。
