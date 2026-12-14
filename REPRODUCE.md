# 复现实验｜从一份答卷到三阶段训练

[回到推文](COMPLETE_TUTORIAL.md) · [下载完整 ZIP](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest) · [估算费用](COMPLETE_TUTORIAL.md#三篇一起跑怎么算钱)

| 想做什么 | 跑哪一段 | 要准备什么 |
|---|---|---|
| 对答案、看模型原始提案、重画图 | A | 解压后的文件，Python 3.11+，不联网 |
| 看 2023 年那两只股票是怎么被挑出来的 | B 的 `case` | Linux、Python 3.12，约 27 MB 魔搭行情 |
| 从日线复算完整五窗 | B 的 `all` | 同上，行情源文件共约 172 MB，已包含 `case` |
| 自己重造训练集 | C，可选 | 包内模板、历史轨迹和约 22 MB 额外行情 |
| 用自己的账号训练 | D | 先安装 B 的依赖；第一阶段无需行情，第二、三阶段先跑 `all` |

大小按归档源文件字节数估算，不含 Python 依赖、分词器、缓存校验文件和转成宽表后的磁盘占用。A、B、C 都不请求付费模型。所有命令默认从解压后的 `pytrio-factor-agent` 根目录开始。

## A. 不下载行情：先看模型交了什么卷

要做正文的四周、六周对照，把下方示范命令里的 `-m quant_tutorial.style_lab` 换成 `plot_volume_case.py --weeks 4` 和 `plot_volume_case.py --weeks 6`。三列余额按 100 起算：`volume` 是只看放量，`combined` 是乘上回落排名，`equal` 是同池等权。中途读数不额外清仓。

如果你没写过 Python，先试这一步。我们把模型当时说过的话、每一轮的分数都存成了文件。下面的程序替你读文件、核对公式、重算分差。**它不会连接模型，也不会下单。**

1. 打开[下载页](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest)，在 `Assets` 里点 `pytrio-factor-agent.zip`，解压。打开能看见 `quant_tutorial` 文件夹和 `estimate_cost.py` 的那一层。
2. 如果电脑上还没有 Python，从 [Python 官网](https://www.python.org/downloads/)安装 Python 3.11 或更新版本。准备接着做云端训练的话，选 3.12。
3. **Windows**：在刚才那个文件夹的地址栏输入 `cmd`，按回车。在弹出的窗口中粘贴下面一行，再按回车：

```bat
py -3 -m quant_tutorial.style_lab
```

**Mac 或 Linux**：打开终端，输入 `cd` 和一个空格，把解压后的项目文件夹拖进终端，按回车。然后运行：

```sh
python3 -m quant_tutorial.style_lab
```

如果提示 `No module named 'quant_tutorial'`，先别急着装包。多半是目录没进对。Windows 输入 `dir`，Mac 或 Linux 输入 `ls`，检查列表里有没有 `quant_tutorial`。

前三行是原模型、低回撤版和高超额版的选择统计。往下找 `2025-08-01/3-6`，查看同题选 A 和 B 的例子。想复算总集篇的百元案例，使用 `python3 -m quant_tutorial.review_lab`，看 `2025-10` 行。

要逐项检查第一、二篇和旧版判断器，另运行 `python3 -m quant_tutorial.revision_decision_report`。旧版五窗为三胜一平；它的选择器与新版不同，分数不能混用。

下面的命令检查随包语料，并重画本系列图表。Windows 把 `python3` 换成 `py -3`。

```sh
python3 prepare_datasets.py check
python3 plot_volume_case.py
python3 plot_series.py
python3 plot_review_lab.py
python3 plot_styles.py
python3 reproduce/alpha101_sft/plot_results.py
```

这一步只复用保存的数值。要从股票行情重新计算，请接着做 B。

## B. 下载哪一份行情？

参考环境是 Linux、Bash、Python 3.12。Windows 请在 [WSL](https://learn.microsoft.com/zh-cn/windows/wsl/install) 中解压运行。行情缓存使用 `fcntl` 文件锁，不能直接在 Windows 的 `cmd` 里跑。以下步骤共用同一个终端和虚拟环境。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r reproduce/feedback_rl/requirements.txt
```

[魔搭 LightGBM_Alpha300](https://modelscope.cn/datasets/qusong0627/LightGBM_Alpha300) 的固定版本为 `99a4b535bab2484e8794ecb50cab7e706fc5b975`。脚本只取交易日历和指定日期的两类日线分区，不用下载整个数据集。日线中的 `symbol` 与 `time` 用来对齐股票和交易日。

| 选择一种命令 | 会准备哪些文件 | 用途 |
|---|---|---|
| `python prepare_datasets.py case` | `reproduce/feedback_rl/work/eval/`，2023-08-01 至 12-07，87 个交易日 | 复算 2023 年持出期，重排首周名单，核对两只股票各 16 根 K 线和四条公式的逐周收益 |
| `python prepare_datasets.py all` | 上一行，加 `reproduce/feedback_rl/work/train/`（2022 年同期，87 日）、`work/self-edit-v1/`（2024-11-01 至 2026-04-30，363 日） | 准备第二阶段训练行情，重放第三阶段五个窗口并与归档逐项核对 |

`case` 正常结束会出现 `2023-10-13 002642.SZ -> 000977.SZ 6 weeks` 和 `case: verified`。`all` 会先核对旧提案，再重建新版 48 张训练卡、验证可见期和持出期，最后是 `all: verified`。第四窗开盘估值不全，保持缺失，不能把它改成持平。只运行 `all` 不会下载分词器，也不启动训练。

**为什么多取一段行情？** 9 月第一天要用前 20 个交易日筛选股票，先读 8 月作预热。周末和假日不造价格。最后一个信号发出、下一交易日开盘进入、再下一周开盘退出，这三个时间点都要落在打分区间内。多取的数据不自动计入收益。

- `daily_backward`：后复权的 `open`、`close`、`volume`、`amount` 进入公式和参考收益计算。交易按下周开盘价估值，按交易金额双边各收 10 bp，调仓只对实际交易额扣费，首笔建仓和期末清仓也计费。
- `daily_unadjusted`：原始开高低量用于诊断一字日、缺失和零成交；[案例脚本](quant_tutorial/volume_case.py)另从未复权分区读取收盘价画蜡烛，不拿后复权收盘和未复权开高低拼图。价格参考不等于能成交。
- 每个窗口生成 `manifest.json` 和 `market.parquet`。缓存分别在 `reproduce/feedback_rl/work/cache/` 与 `work/revision-cache/`。网络中断可重跑原命令，会校验并复用已完成的分区。若提示哈希不符，先核对固定版本、依赖和报错路径，不要关闭校验。拿不准时在新的解压目录重新准备。

[首周原始读数和逐周收益](examples/volume-case.json) · [评分器](quant_tutorial/scoring.py) · [固定窗口和评测规则](examples/self-edit-v1/plan.json)

## C. 训练题是怎么做出来的？

**第一阶段，教模型写公式。** [第一个样本](reproduce/alpha101_sft/corpora/alpha-intent-v1/train/messages.jsonl)的研究意图是「以每只股票最近2日的平均收盘价作为比较指标，输出当日各股的百分位名次。」答案是 `{"expression":"rank(ts_mean(close,2))"}`。由模板生成 12 个运算族、288 条训练对话。留出另外 6 族、144 题。去掉字段和常量后算子结构不重叠。答案键与盲题分开保存，两个固定的合成面板负责检验数值与缺失位置。这里根本不需要 A 股行情。

**第二阶段，没有一份现成的“正确改式”表。** 用 `all` 准备的 2022 年 9 月行情做工具反馈，10–11 月给最终提交打分。训练时从自己的初始权重重新采四条轨迹。包内的[历史轨迹](reproduce/feedback_rl/results/train/trajectories.jsonl)是供核对的记录，不能把它的旧采样概率当作自己模型的。2023 年相同时段只作这一阶段的评测。

**第三阶段，学习个人偏好。** `all` 取前两批行情作训练示范，用后续 4 个可用窗口生成测试题。每题比较两份回测，训练 24 对、测试 20 对，各交换位置再问一次。卡片由 `python -m quant_tutorial.style_lab --rebuild` 核对。旧的换式判断作为历史回放保留。

**旧版实验（可选）。** 旧的 4B 中文公式实验提供三条轨迹，取各自首个有效式与后续不同式配对。2022-04-08 至 05-13 的反馈进入提示，05-16 至 06-27 的改式净超额减原式净超额只用于打标签。超过 +1 个百分点接受，低于 −1 保留，其余暂缓。共 10 对，依次为 2、6、2，实际只有一个市场窗口。训练的是 27B。六道秋季题是已公开的开发题，不是新盲测。

第一篇及旧版第三篇语料已随包提供。要检查它们能否从原料重新生成，在 B 的环境中执行：

```sh
python prepare_datasets.py rebuild
```

脚本会在临时目录重建两套文件，另取 2022-03-01 至 06-27 的日线作旧实验原料，逐文件比对后输出 `rebuild: verified`。原训练语料不会被覆盖。[统一入口](prepare_datasets.py) · [公式题生成器](reproduce/alpha101_sft/quant_tutorial/corpus.py) · [配对标注器](quant_tutorial/revision_training.py)

## D. 用自己的账号从头训练

只想做第一次微调，先完成 B 里的环境安装即可。分词器脚本会联网下载并校验四个文件，不下载 27B 权重。先运行不计费的预检：

```sh
(
  set -eu
  cd reproduce/alpha101_sft
  python prepare_tokenizer.py
  python -m quant_tutorial.train_epoch --output work/sft-check
)
```

输入 `64407` 个 token，监督位置 `4224`。预检对上之后再决定是否训练。

### 先跑第一篇（会计费）

到 [PyTRIO](https://pytrio.com/) 确认模型权限、余额和当前费率，准备 API Key。再到 [SwanLab](https://swanlab.cn/) 准备记录训练曲线的账号、项目名和 API Key。把密钥当密码保管，不要写进共享代码或截图。

如果终端里还没配置过这些变量，依次运行下面三行。前两次粘贴密钥时屏幕不显示字符，按回车即可。第三次输入你的 SwanLab 项目名。

```bash
read -rsp 'PyTRIO API Key: ' PYTRIO_API_KEY; echo
read -rsp 'SwanLab API Key: ' SWANLAB_API_KEY; echo
read -rp 'SwanLab 项目名: ' SWANLAB_PROJ_NAME
export PYTRIO_API_KEY SWANLAB_API_KEY SWANLAB_PROJ_NAME
```

确认预算后再执行这段。它做 18 次更新，随后让模型答 16 道开发题。输出目录要用一个尚不存在的新名字。

```sh
(
  cd reproduce/alpha101_sft || exit 1
  python -m quant_tutorial.train_epoch --output work/my-epoch1 --execute
)
```

完成后，打开 `reproduce/alpha101_sft/work/my-epoch1/`。`dev_answers.jsonl` 是你的模型交的答卷，`checkpoint.json` 里有继续训练要用的 `state`。**先翻翻自己的答卷。** 它有没有把开盘价写成收盘价？有没有在公式之外多说几句？这比只看损失曲线更容易发现下一步该教什么。

### 第二篇：训练自主修改能力

在 B 完成 `python prepare_datasets.py all`，再在根目录运行以下本地预检。第一篇的环境变量仍需在付费命令执行时有效。

```sh
(cd reproduce/feedback_rl && python prepare.py tokenizer && python train.py)
python reproduce/alpha101_sft/prepare_tokenizer.py
python -m quant_tutorial.style_run --style drawdown --baseline
```

以下第二篇命令会计费，从你自己的第一篇存档继续。每一阶段使用新的输出目录。

```sh
(
  set -eu
  cd reproduce/alpha101_sft
  SFT_STATE=$(python -c 'import json; print(json.load(open("work/my-epoch1/checkpoint.json"))["state"])')
  cd ../feedback_rl
  python train.py --execute --state "$SFT_STATE" \
    --state-config ../alpha101_sft/work/my-epoch1/config.json --output work/my-train
)
```

若四条轨迹奖励完全相同，训练器会跳过更新；没有 `final_state` 就不能继续。用归档复算不用这一步。

### 第三篇：把你自己的选择交给模型

无需改代码。从根目录做下面两组题，输入 A 或 B。24 对训练公式有 23 份不同的数值题面，重复的一份自动沿用原选择。若前面已保存 `my-choices.json`，跳过第一行。20 对测试题另存一份，不参与训练。不要分享个人答卷。

```sh
python3 -m quant_tutorial.style_lab --label my-choices.json
python3 -m quant_tutorial.style_lab --test-label my-check.json
python -m quant_tutorial.style_run --labels my-choices.json --baseline \
  --checkpoint reproduce/feedback_rl/work/my-train/checkpoint.json
```

确认 `steps=12`、`calls=80` 和本次预估用量。以下第一条命令计费，第二条只做本地比对。训练请求会把题卡和你的示范选择发给 PyTRIO，测试标签留在本地。SwanLab 记录训练配置与指标。不要使用包含真实账户信息的文件名或目录名。

```sh
python -m quant_tutorial.style_run --labels my-choices.json --baseline --execute \
  --checkpoint reproduce/feedback_rl/work/my-train/checkpoint.json --output work/my-style
python -m quant_tutorial.style_lab --compare work/my-style --test-label my-check.json
```

比较更新前后的符合次数。`work/my-style/checkpoint.json` 中 `after` 是推理权重引用，`state` 可供继续训练。断线先看 `checkpoint.json`、`steps.jsonl` 和服务端状态，`optimizer_pending` 表示更新尚未确认，别直接重提。两份模拟模型的复现命令、卡片和读数见[第三篇](PART_3_REVISION_TRAIN.md)。

历史版本的固定规则实验与扩展评测另见 [v1.4.0 指南](https://github.com/Hansa-One/pytrio-factor-agent/blob/v1.4.0/REPRODUCE.md)。
