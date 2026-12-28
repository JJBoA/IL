# 单退化增量训练与自适应双专家复原

目标是用单退化图像和对应的清晰目标，学习怎样串联最多两位专家。测试时，模型只读取退化图像。三种任务分别为去高斯噪声 N、去高斯模糊 B 和逆 Gamma 低光增强 L。默认学习顺序为 N → B → L。

本扩展复用仓库的 `RestormerAdapters`，保留原论文的训练脚本和五域实验。原仓库中的运动模糊偶尔叠加噪声，低光也包含传感器噪声。本实验在 `restormer/compositional/data.py` 独立生成三种纯退化，避免训练时提前出现目标组合。

新环境请先阅读[服务器安装与同步说明](SERVER.md)。

## 快速复现

以下命令均在仓库根目录运行。先激活已安装依赖的 Python 环境。默认使用 CPU，训练、评测或推理可加 `--device cuda`。小规模实验只需 12 张训练图和 6 张独立验证图。

```bash
export PYTHONPATH=restormer
python -m unittest discover -s tests -v
```

如果需要在新环境中准备数据，可按原 README 安装依赖并下载完整 DIV2K，或使用以下子集下载方式。下载脚本跳过已存在的 PNG，只用于学术研究。请遵守 [DIV2K 的使用与引用要求](https://data.vision.ee.ethz.ch/cvl/DIV2K/)。

```bash
python -m pip install remotezip==0.12.6
python -m compositional.prepare --train 12 --valid 6
mkdir -p weights
W=weights/gaussian_color_denoising_blind.pth
test -f "$W" || curl -fL https://github.com/swz30/Restormer/releases/download/v1.0/gaussian_color_denoising_blind.pth -o "$W"
```

### 从官方去噪权重开始

```bash
W=weights/gaussian_color_denoising_blind.pth
OUT=runs/div2k-nbl
python -m compositional train --weights "$W" \
  --train-dir datasets/DIV2K/DIV2K_train_HR --limit 12 \
  --size 40 --steps 150 --states 48 --batch 1 --head-steps 240 \
  --seed 42 --out "$OUT"
python -m compositional test --test-dir datasets/DIV2K/DIV2K_valid_HR --limit 6 \
  --checkpoints "$OUT/N.pt" "$OUT/NB.pt" "$OUT/NBL.pt" \
  --size 40 --threshold 0 --seed 42 --out "$OUT"
```

这组参数用于快速验证。正式实验应使用更多训练图、更大的裁块、充分训练的适配器、多次独立运行和未参与调参的测试集。增大 `--states` 可以增加原型和收益头的训练样本数。用 `--order NLB` 和独立输出目录可交换后两阶段，评测时依次传入 N、NL、NLB 的检查点。

使用 `--save-examples` 可为每个评测样本输出四张 PNG。下面单独保存第 1 张验证图中等强度的 9 类对比，使用较大的中心裁块方便查看。该组图不计入上述 40 像素裁块的汇总。

```bash
python -m compositional test --test-dir datasets/DIV2K/DIV2K_valid_HR \
  --checkpoints "$OUT/NBL.pt" --limit 1 --levels 1 --size 96 \
  --save-examples --out runs/examples-96
```

### 逐阶段接收新任务

每个文件夹都只放该阶段可用的清晰图，不要求历史图仍在磁盘上。下列命令中的 `data/N`、`data/B`、`data/L` 代表互不重叠的目录。

```bash
python -m compositional train --weights "$W" --next-task N --train-dir data/N --out runs/stream
python -m compositional train --resume runs/stream/N.pt --next-task B --train-dir data/B --out runs/stream
python -m compositional train --resume runs/stream/NB.pt --next-task L --train-dir data/L --out runs/stream
```

连续运行三个任务时，程序将按名称排序后的文件依次分给 N、B、L，交换训练顺序不改变分组。各阶段只存模型、统计量、配置和训练文件名与摘要，不保存旧图像或中间图。会检查文件内容摘要以拒绝跨阶段或训练与评测之间重复的相同文件。重新压缩、裁剪后的同源图仍需自行按清晰底图分组。根据 [Restormer 官方训练说明](https://github.com/swz30/Restormer/blob/main/Denoising/README.md)，去噪预训练用到了 DIV2K 等数据。此处的文件检查只覆盖本次实验，无法证明所有预训练样本都与测试集无交集。

### 无标签推理

```bash
python -m compositional predict --checkpoint runs/div2k-nbl/NBL.pt \
  --input input.png --output runs/restored.png --threshold 0
```

模型按原图大小计算，边缘反射填充到 8 的倍数，再裁回原尺寸。完整网络处理大图会占用较多内存，可先用小图。输出 `route` 表示**修复顺序**，`predicted_second_db` 表示候选第二步的最高预测收益。

## 方法

1. 第一阶段加载 [Restormer 官方彩色盲去噪权重](https://github.com/swz30/Restormer/releases/tag/v1.0)。通过权重键识别 LayerNorm 类型并核对主干参数。去噪使用主干，后续每个任务只训练一套新适配器，使用 AdamW、L1 和梯度裁剪。训练结束后冻结新专家。另有 `--tiny` 模式可从头训练缩小版网络，仅用于功能测试。
2. 每一阶段用当前任务的单退化训练图建立一个新原型。使用冻结主干第一层编码器最后一个块的特征，分别归一化通道均值和标准差，再拼接归一化。推理时通过余弦相似度选择第一专家。
3. 在当前任务上，将单退化图 X 与清晰图 Y 分别交给同一历史专家，得到两种状态 Z。每个任务都加入直接使用 X 或 Y 的恒等路径，以便首任务也能学习收益。对每个 Z 只调用当前新专家计算标签。令 `e(A) = MSE(A,Y) + 1e-8`，收益为 `10 log10(e(Z) / e(E_new(Z)))`。生成状态和标签时不反向更新专家。
4. 每幅图的描述符含 RGB 均值和标准差、亮度五处分位数、横纵梯度及 Laplacian 和局部高频响应的幅值统计，共 27 维。将输入、第一次修复图和带符号差值的描述符拼成 81 维，用当前任务的统计量标准化，将训练时恒定的列屏蔽。每位专家独立训练 81 → 64 → 16 → 1 的 MLP，使用 Huber 损失。`--rank-weight` 可选配对排序损失，默认 0。
5. 第二步只比较尚未使用的专家。最大预测收益严格超过 `--threshold` 才继续，否则直接返回第一步结果。首阶段没有可选的第二位专家。阈值应预先确定或在独立验证集上选取。

## 评测

训练强度在各自的最小值和最大值之间均匀采样。测试强度按 `--levels 0 1 2` 选取，双退化的两种算子取相同等级。噪声与测试裁块跨阶段固定。

| 算子 | 低 | 中 | 高 |
|---|---:|---:|---:|
| N 的标准差 | 15/255 | 25/255 | 40/255 |
| B 的标准差（像素） | 0.8 | 1.4 | 2.0 |
| L 的 Gamma | 1.6 | 2.2 | 2.8 |

`case=NB` 表示先加噪、再模糊，`route=BN` 表示先去模糊、再去噪。三个阶段依次评测 1、4、9 种情况。每张验证图取一个中心裁块，因此 108 个双退化观测只来自 6 张底图。

| 方法 | 说明 |
|---|---|
| input / rwf | 未处理的输入和同一批专家上的原型单选基线 |
| top2_mean / fixed | 前两名并行平均，或按学习顺序串联 |
| reroute | 第一次修复后重新匹配原型并强制选另一位专家 |
| restored_only | 只观察第一次复原结果的 27 维描述符 |
| no_pair | 保留残差特征，去掉清晰对照分支 |
| always_two | 保留残差和配对监督，强制调用不同的第二位专家 |
| full | 完整方法 |
| confirmed | 可选的附加收益检查，复用原有权重 |
| known_single / known_forward / known_reverse | 已知真实任务，固定调用对应专家或两种顺序，诊断专家本身是否遗忘 |
| oracle_single / oracle_pair | 已知真实组合并用目标逐图选最优单专家或双专家顺序，仅用于分析潜力 |

### 可选的附加收益检查

该可选对照用于评估收益检查能否减少误修。使用同一个收益头，把当前图像作为输入和初步复原结果，将差值置为零，即取训练中已有的恒等路径。第一步按原型相似度遍历，只有直接收益超过阈值才接受适配器，遇到去噪主干 N 则直接使用。第二步取原联合特征预测值和当前图像直接预测值的较小者，再按同一阈值选取或停止。这样只额外计算描述符和 MLP。

在 `predict` 上加 `--confirm-gain` 使用该规则。在 `test` 上加这个选项会保留原方法，并增加 `confirmed` 行。以下命令在另外 6 张底图上测试，`--routing-only` 跳过消融和使用真值的对照。

```bash
python -m compositional.prepare --train 12 --valid 12
python -m compositional test --test-dir datasets/DIV2K/DIV2K_valid_HR \
  --offset 6 --limit 6 --checkpoints "$OUT/N.pt" "$OUT/NB.pt" "$OUT/NBL.pt" \
  --size 40 --threshold 0 --seed 43 --confirm-gain --routing-only --out runs/div2k-holdout
```

若需另跑顺序微调和联合训练两种对照，使用下面的独立入口。两者均从同一去噪主干出发。顺序微调每次只看新任务，联合训练轮流使用三种单退化，额外更新总数相同。联合训练允许访问旧数据，应单独报告。

```bash
python -m compositional baselines --weights "$W" \
  --train-dir datasets/DIV2K/DIV2K_train_HR --limit 12 \
  --test-dir datasets/DIV2K/DIV2K_valid_HR --test-limit 6 \
  --steps 150 --batch 1 --size 40 --out runs/backbone-controls
```

## 输出文件

- `training.json` 记录各阶段数据和训练配置、损失、新增适配器与正式收益头参数量。消融头只用于对比，不计入正式方法参数量。
- `observations.csv` 记录每张图的路径、强度、预测收益、实际第二步收益、RGB PSNR 和 SSIM。
- `summary.csv` 按阶段、方法、退化类型汇总。二次负收益率的分母仅包含实际串行执行第二步的样本，未触发时留空。`calls` 是单个策略实际需要的复原专家数，未计入浅层原型提取与评测额外运行的其他策略。
- `retention.csv` 逐项比较同一退化。`delta_db` 是本阶段相对于首次可评测时的变化。`forgetting_db` 为此前最高 PSNR 减当前 PSNR，负值代表进步。对比固定专家和盲路由可区分参数遗忘与路由变化。
- `route_changes.csv` 对齐相邻评测阶段中同一张图、同一强度和同一退化顺序的结果。记录改变专家路径的次数、新专家介入次数，以及路径改变和未改变两组各自的平均 PSNR 变化。
