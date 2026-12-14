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

要做正文的四周、六周对照，把下方示范命令里的 `-m quant_tutorial.review_lab --transfer` 换成 `plot_volume_case.py --weeks 4` 和 `plot_volume_case.py --weeks 6`。三列余额按 100 起算：`volume` 是只看放量，`combined` 是乘上回落排名，`equal` 是同池等权。中途读数不额外清仓。

如果你没写过 Python，先试这一步。我们把模型当时说过的话、每一轮的分数都存成了文件。下面的程序替你读文件、核对公式、重算分差。**它不会连接模型，也不会下单。**

1. 打开[下载页](https://github.com/Hansa-One/pytrio-factor-agent/releases/latest)，在 `Assets` 里点 `pytrio-factor-agent.zip`，解压。打开能看见 `quant_tutorial` 文件夹和 `estimate_cost.py` 的那一层。
2. 如果电脑上还没有 Python，从 [Python 官网](https://www.python.org/downloads/)安装 Python 3.11 或更新版本。准备接着做云端训练的话，选 3.12。
3. **Windows**：在刚才那个文件夹的地址栏输入 `cmd`，按回车。在弹出的窗口中粘贴下面一行，再按回车：

```bat
py -3 -m quant_tutorial.review_lab --transfer
```

**Mac 或 Linux**：打开终端，输入 `cd` 和一个空格，把解压后的项目文件夹拖进终端，按回车。然后运行：

```sh
python3 -m quant_tutorial.review_lab --transfer
```

如果提示 `No module named 'quant_tutorial'`，先别急着装包。多半是目录没进对。Windows 输入 `dir`，Mac 或 Linux 输入 `ls`，检查列表里有没有 `quant_tutorial`。

第一行应为 `同题复测：16/24 → 24/24`。找 `2025-10` 看原式和改式的净收益，再找 `2024-06`，比较两份权重在新提案中唯一一次改变持仓的结果。`--transfer` 只追加作者已存档的新题复算，不会触发采样。

要逐项检查第一、二篇和旧版判断器，另运行 `python3 -m quant_tutorial.revision_decision_report`。旧版五窗为三胜一平；它的选择器与新版不同，分数不能混用。

下面的命令检查随包语料，并重画本系列图表。Windows 把 `python3` 换成 `py -3`。

```sh
python3 prepare_datasets.py check
python3 plot_volume_case.py
python3 plot_series.py
python3 plot_review_lab.py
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

**第三阶段，教模型按可见证据审查改式。** `all` 已经复用了前两组行情。8 个模板在 2022 年与 2023 年的 9–10 月、10–11 月打分，过滤无效分数，各类按哈希排序取 16 对。历史窗口互有重叠。训练标签只看整窗差与分周胜负，不使用后一个月。`python -m quant_tutorial.review_lab --rebuild` 可再次验证这批训练题及评测。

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

### 后两篇的预检（不计费）

在 B 完成 `python prepare_datasets.py all`。以下预检只使用归档和本地文件，分词器在不同子工程中各有固定的相对路径。`review_run` 这里使用的是作者第二篇的归档记录，付费命令才换成你自己的。

```sh
(
  set -eu
  cd reproduce/feedback_rl
  python prepare.py tokenizer
  python train.py
)
python reproduce/alpha101_sft/prepare_tokenizer.py
python -m quant_tutorial.review_run
```

### 继续训练和五窗推理（会计费）

第一篇训练和后两篇预检成功后再执行。确保密钥仍在当前终端生效，使用没有创建过的输出目录。下方例子从第一篇的 `work/my-epoch1` 接着训练。

```sh
(
  set -eu
  cd reproduce/alpha101_sft
  SFT_STATE=$(python -c 'import json; print(json.load(open("work/my-epoch1/checkpoint.json"))["state"])')
  cd ../feedback_rl
  python train.py --execute --state "$SFT_STATE" \
    --state-config ../alpha101_sft/work/my-epoch1/config.json --output work/my-train
  cd ../..
  python -m quant_tutorial.review_run --execute \
    --checkpoint reproduce/feedback_rl/work/my-train/checkpoint.json --output work/my-review
  python -m quant_tutorial.review_lab --run work/my-review
)
```

第二篇若所有奖励相同会跳过更新。没有 `final_state` 就不能继续。第三篇从该存档恢复，重新初始化优化器。它固定随包的八条改式，不会重新生成候选。训练 12 步，保存前后两个 sampler，各采 24 次，写出 `answers.jsonl`，再存 `lock.json`，最后核算持出期。固定种子并不保证重训能逐字复现作者的结果。

断线时先核实服务端和 `checkpoint.json`。`optimizer_pending` 代表一次更新尚未确认，不要重提。仅 `status=evaluating` 时，可将 `review_run` 命令的 `--execute` 换成 `--resume-eval`，其他路径不变；只接着采样，不更新模型。

| 阶段 | 目标 | 更新 | 下一步所用文件 |
|---|---|---:|---|
| 写公式 | 公式 JSON 和结束符 | 18 | `checkpoint.json` 的 `state` 和同目录 `config.json` |
| 看反馈改式 | 提交的组内相对奖励 | 1 | `checkpoint.json` 的 `final_state` |
| 判断修改 | 动作词和结束符 | 12 | `checkpoint.json` 的 `before`、`after` |

## E. 可选：追加 2024 年提案与明确提示词对照

在 B 的环境下运行 `python prepare_datasets.py transfer`。约 97 MB 的行情源文件，覆盖 2023-11-01 至 2025-01-27，缓存与 `all` 部分重叠。默认验证现有归档，不调用模型。

以下命令才会再次计费，不做参数更新。它用第二篇的权重新提案、对两版模型做同题评测，再给第二篇权重明示门槛。四个窗口共最多 56 次采样，作者这次 53 次。新提案不可直接和作者的逐题动作对齐，请看自己输出的 `report.json`。若中断，沿用同一目录可复用已经保存的回答。

```sh
python -m quant_tutorial.review_transfer --execute \
  --checkpoint work/my-review/checkpoint.json --output work/my-transfer
```

[第一篇](reproduce/alpha101_sft/README.md) · [第二篇](reproduce/feedback_rl/README.md) · [第三篇](PART_3_REVISION_TRAIN.md)
