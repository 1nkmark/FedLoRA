# Table 1 服务器命令

## 日常只需两条命令

登录服务器后进入项目，查看显卡状态。脚本自动选择项目环境、数据、模型和输出目录。 GPU 命令最后的 `2` 是物理显卡编号，可换成其他可用卡。

```bash
cd /data/jch/projects/FedLoRA
nvidia-smi
```

**第一步，前置验证。**

```bash
./table1 check 2
```

看到 `CHECK_PASS check both` 后再执行第二步。验证会跑两个数据集的单图前向、单批训练、全测试集 Zero-Shot、五种方法的小规模训练与校准，以及 FedAvg 完整第 1 轮和校准。验证模型自动清理，日志保留。完整第 1 轮耗时较长。

**第二步，正式复现。**

```bash
./table1 run 2
```

按 CIFAR-100-LT、Places-LT 顺序串行运行，每个数据集依次训练 FedAvg、FFA-LoRA、LoRA-FAIR、Fed-GraB*、FedPuReL GM，各 100 轮，随后分别校准、评估。看到 `TABLE1_DONE` 后查看 26 行结果：

```text
/data/jch/outputs/FedLoRA/table1/table1.csv
```

CSV 的 `_draft` 是初稿数值，`_error_pp` 为实测减初稿的百分点差。全量正式命令会自动汇总。

## 可选命令

| 需求 | 命令 |
|---|---|
| 检查依赖、权重、数据和单元测试 | `./table1 env` |
| CPU 单图检查，含环境检查 | `./table1 cpu` |
| 预览正式任务，不启动训练 | `./table1 plan` |
| 仅跑两个数据集的 Zero-Shot | `./table1 zero 2` |
| 仅跑五种方法的小规模训练和校准 | `./table1 smoke 2` |
| 仅跑两个数据集的 FedAvg 完整首轮和校准 | `./table1 round 2` |
| 只验证 CIFAR-100-LT | `./table1 check cifar 2` |
| 只验证 Places-LT | `./table1 check places 2` |
| 只跑 CIFAR-100-LT 正式实验 | `./table1 run cifar 2` |
| 只跑 Places-LT 正式实验 | `./table1 run places 2` |
| 分开跑完两个数据集后汇总 | `./table1 report` |

## 双卡并行

在两个独立终端或 tmux 窗口进入项目。验证通过后分别执行以下命令。

终端 A
```bash
./table1 run cifar 0
```

终端 B
```bash
./table1 run places 1
```

两边都显示 `DATASET_DONE` 后执行 `./table1 report`。单个任务失败时只重跑该任务。断点沿用各数据集和训练器原有的 latest.pt。重复启动同一数据集会提示 busy；全量 run 和 report 需要同时取得两个数据集的锁。

脚本显示剩余显存和利用率，不按利用率拦截。服务器允许共享时可选择已有任务的卡，注意显存不足会导致 OOM。程序内部显示 cuda:0 正常。训练仍使用 batch 32、FP32 和原 LoRA 配置。

## 中断、日志与异常

- 长任务建议先运行 `tmux new -s fedlora`，进入项目再启动。按 Ctrl+B 后按 D 离开，用 `tmux attach -t fedlora` 返回。
- 正式任务中断后重跑原命令。训练从各方法的 latest.pt 恢复，已经训练完成的方法会重新执行校准与评估。预检从头运行。不要在恢复期间切换源码、环境或数据。
- 日志在 `/data/jch/outputs/FedLoRA/preflight/` 和 `/data/jch/outputs/FedLoRA/table1/`，GPU 日志按 cifar、places 或 both 分目录，文件名含物理卡号。每次启动打印具体路径。
- 出现 `REVIEW_DIFFERENCE` 表示 Zero-Shot 至少一项保留两位小数后与初稿不同，验证停止。先查看日志中的 diff_pp，核对类别名、划分、预处理和权重。可用 `./table1 zero places 2` 单独复查。正式命令独立运行，不自动判定此前是否已验证。
- 脚本按当前服务器目录布局查找同一工作根目录下的 envs/fedlora、datasets/fedlora/{cifar,places} 和 cache/clip，无需下载数据。
