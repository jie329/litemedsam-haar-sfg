# LiteMedSAM P4-B · Colab 快速启动

## 三步启动

1. 在 Google Drive 的「我的云端硬盘」新建私人文件夹 `LiteMedSAM_Polyp`。将 `colab_upload_pack/` **里面的四个文件**和项目 `checkpoints/lite_medsam.pth` 一起放在该目录第一层。保留两个 ZIP 压缩包的原名和内容，等待上传完成。
2. 用 Google Colab 打开 `colab_p4b_runner.ipynb`，在「运行时 → 更改运行时类型」选择 GPU。只执行自己核验过的包，同一文件夹同时只启动一个运行时。
3. 选择「运行时 → 全部运行」，按提示授权挂载 Drive。运行中断后同样点击「全部运行」。看到六条完成记录后，在 `runs_colab/` 中查看结果。

```text
/content/drive/MyDrive/LiteMedSAM_Polyp/
├── code_repo.zip
├── data_pranet.zip
├── lite_medsam.pth
├── colab_p4b_runner.ipynb
├── COLAB_QUICKSTART.md
└── runs_colab/                 自动建立
```

## 数据和选模约束

- Notebook 将代码、官方权重及数据放到 `/content/work/` 下的独立工作目录。安装缺失依赖并检查 GPU、显存与 FP16。源码包已内置 MedSAM 官方提交 `b0fab476e54e631dd412b25e0db9fdf2a2b0f54c` 及许可证，无需 GitHub 克隆。使用 Colab 自带的 CUDA PyTorch，要求 Python 3.11 或以上。
- 权重 SHA-256 为 `79d8c9dca6db4d69d3f905579e5250af05e859fff9c1f543e89a513c3028ce76`。启动时核对所有文件、固定划分和 P0 审计。无需执行 `prepare_splits.py`。
- B2、p3_sfg、p3_with_ll 依次运行训练种子 123 和 2026。划分种子固定 42，训练 1,305 张，验证 145 张。仅训练集启用增强。唯一运行时覆盖项为 `--num_workers 2`，与 Windows 的 0 个工作进程相比，增强随机数序列可能不同。硬件、软件版本和恢复时更换 GPU 也可能影响数值，跨平台结果应单独标注。
- 只按验证集 Dice 保存最优模型和早停。每个实验在 Drive 落盘并验证 `TRAIN_LOCK.json` 之后才运行一次独立测试。逐图 CSV 仅用于配对统计。默认不重跑 seed 42，也不读取旧运行目录。代码包中的 `EXPERIMENTS.md` 是本地历史记录。

## 断点与结果

- 每轮结束，`runs_colab/_state/<exp_name>/training/` 交替保留两个带 SHA-256 的恢复点，包括当前和最优可训练参数、优化器、学习率、AMP、随机数及早停状态。测试按完整子集写入 `subsets/`。重连时先校验来源和哈希，已锁定的训练直接进入评测恢复，已记录子集沿用原值。正在执行或尚未完成同步的一轮或一个子集可能需要重算。Notebook 不延长 Colab 的运行时限。
- `runs_colab/<exp_name>/` 保留 `best_model.pth`、`config.yaml`、`meta.json`、`metrics.csv`、`curves.png`、`failure_cases/`（仅验证集）、`TRAIN_LOCK.json`、`test_metrics.md` 和 `test_per_image.csv`（798 行）。`DONE.json` 最后写入，包含运行 ID 和上述文件 SHA-256。队列再次启动时自动跳过所有校验通过的任务。请为上传文件、运行结果和轮次恢复点预留数 GB 空间。
- 若提示文件缺失或哈希不符，保留原目录，核对上传是否结束、是否选对版本，恢复对应原文件后重新运行。请勿删除完成标志或手工改写哈希。若显示 CUDA 不可用，检查运行时类型与 GPU 配额。
- 如需回本地做九组统计，将六个完成目录复制到项目的 `runs/` 下，与三份 seed 42 正式目录配对。保留已存在的历史目录，按路径明确选择对应六次 Colab 输出。不要混合不同来源的同模型同种子运行。
