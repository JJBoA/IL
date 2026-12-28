# 用 Git 在 Linux 服务器运行组合复原实验

## 首次拉取

```bash
git clone https://github.com/JJBoA/IL.git ~/IL
cd ~/IL
```

如果已经克隆过这个仓库，在该克隆的根目录执行 `git pull --ff-only origin main` 即可。解压的迁移包没有 Git 历史，请单独克隆到新目录，再按需拷贝权重和数据。

## 安装运行环境

以下命令适用于有 Conda 的 Linux x86-64 服务器。已有可用的 PyTorch 环境时，直接激活该环境并安装 `requirements-server.txt` 中的依赖即可。

```bash
conda create -n il-rwf python=3.11 -y
conda activate il-rwf
```

根据显卡和驱动选择匹配的 PyTorch 与 torchvision。可参考 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 和 [历史版本](https://pytorch.org/get-started/previous-versions/#v231)。以下示例使用支持 CUDA 12.1 的 PyTorch 2.3.1，CPU 环境可将最后的 cu121 改为 cpu。

```bash
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-server.txt
bash verify-server.sh cuda
```

无 GPU 时运行 `bash verify-server.sh cpu`。脚本会在所选设备上执行一次前向计算，然后运行 CPU 单元测试。刚克隆时没有权重，会用缩小版主干和合成输入做功能检查。传入检查点路径可以验证已训练模型。这个检查不衡量复原质量。

每次开新终端，运行实验前先切换到项目目录、激活环境并设置 Python 导入路径。

```bash
cd ~/IL
conda activate il-rwf
export PYTHONPATH="$PWD/restormer"
```

## 选择模型和数据来源

Git 管理代码和说明。实验权重、数据、虚拟环境与运行目录不会随代码同步。

**直接使用训练好的模型**。在持有权重的本地项目根目录执行下列命令。将 USER 和 HOST 替换为服务器用户名和地址。这里假定服务器已克隆到 ~/IL。

```bash
ssh USER@HOST 'mkdir -p ~/IL/runs/div2k-nbl'
scp runs/div2k-nbl/NBL.pt USER@HOST:~/IL/runs/div2k-nbl/
```

回到服务器项目根目录。把待处理图片放在 input.png，或指定已有图片的路径。

```bash
bash verify-server.sh cuda runs/div2k-nbl/NBL.pt
python -m compositional predict --device cuda --checkpoint runs/div2k-nbl/NBL.pt \
  --input input.png --output runs/prediction.png
```

需要比较三个阶段的遗忘时，还要复制 N.pt 和 NB.pt，使用与训练集分开的验证图。

**从官方去噪权重开始训练**。在服务器项目根目录，按[实验说明](COMPOSITIONAL.md#快速复现)下载官方主干和 DIV2K 子集。向训练或评测命令添加 `--device cuda` 使用 GPU。另选输出目录，例如 `--out runs/server-train`，避免覆盖已有模型。

## 后续同步

在本地提交并推送代码后，在服务器执行以下命令。服务器上若有自行修改的文件，请先检查并妥善保留。

```bash
cd ~/IL
git status --short
git pull --ff-only origin main
```
