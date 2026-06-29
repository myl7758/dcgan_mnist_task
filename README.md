# 生成模型课程作业：DCGAN on MNIST + FID

本项目选择 **DCGAN** 方案完成课程作业。相较 DDPM/扩散模型，DCGAN 结构更简单、训练流程更短、代码量更少，更适合作为“简单生成模型 + 端到端训练 + FID 指标”的作业提交版本。

## 1. 项目内容

```text
dcgan_mnist_assignment/
├── README.md
├── REPORT.md
├── requirements.txt
├── environment.yml
├── pyproject.toml
├── scripts/
│   ├── train.sh
│   ├── fid.sh
│   └── generate.sh
└── src/
    └── dcgan_mnist/
        ├── __init__.py
        ├── models.py          # Generator / Discriminator
        ├── train.py           # 端到端训练，训练后可自动计算 FID
        ├── fid.py             # 单独计算 FID
        ├── generate.py        # 使用训练好的模型生成样例图
        └── utils.py
```

## 2. 环境配置

### 方式 A：pip

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 方式 B：conda

```bash
conda env create -f environment.yml
conda activate dcgan-mnist
pip install -e .
```

> 说明：第一次计算 FID 时，`torchmetrics/torch-fidelity` 可能会自动下载 Inception 权重，需要联网。

## 3. 一键训练并计算 FID

```bash
bash scripts/train.sh
```

默认参数：

- 数据集：MNIST，自动下载到 `data/`
- 模型：DCGAN
- epoch：10
- batch size：128
- 训练后自动计算 FID，默认使用 5000 张真实图像和 5000 张生成图像

训练输出：

```text
outputs/dcgan_mnist/
├── checkpoints/
│   ├── generator_final.pt
│   └── discriminator_final.pt
├── samples/
│   ├── epoch_001.png
│   └── ...
├── generated_grid.png
├── training_log.json
├── metrics.json
└── fid_result.json
```

## 4. 手动运行命令

### 4.1 训练 DCGAN

```bash
python -m dcgan_mnist.train \
  --epochs 10 \
  --batch-size 128 \
  --fid-samples 5000
```

如果只想先快速测试代码能否跑通，可以减少 epoch 和 FID 样本数：

```bash
python -m dcgan_mnist.train \
  --epochs 1 \
  --batch-size 64 \
  --fid-samples 200 \
  --device auto
```

### 4.2 单独生成图片

```bash
python -m dcgan_mnist.generate \
  --checkpoint outputs/dcgan_mnist/checkpoints/generator_final.pt \
  --output outputs/dcgan_mnist/generated_grid.png
```

### 4.3 单独计算 FID

```bash
python -m dcgan_mnist.fid \
  --checkpoint outputs/dcgan_mnist/checkpoints/generator_final.pt \
  --num-samples 5000
```

## 5. FID 指标说明

FID 全称为 **Fréchet Inception Distance**。本项目将 MNIST 的 1 通道 28×28 图像转换为 3 通道 299×299 图像，再送入 Inception 网络提取特征，计算真实图像分布与生成图像分布之间的距离。

一般来说：

- FID 越低，生成图像分布越接近真实图像分布。
- 训练 epoch、随机种子、硬件、FID 样本数不同，最终分数会有波动。
- 作业提交时建议在 `metrics.json` 或 `fid_result.json` 中记录最终 FID 分数。

## 6. 推荐提交材料

提交整个项目目录或 zip 包，并附上以下运行结果：

1. `outputs/dcgan_mnist/generated_grid.png`：生成图像示例。
2. `outputs/dcgan_mnist/metrics.json`：训练信息和最终 FID。
3. `outputs/dcgan_mnist/fid_result.json`：FID 计算结果。
4. `REPORT.md`：方法、模型结构、训练方法和指标说明。
