# 课程作业报告：基于 PyTorch 的 DCGAN 生成 MNIST 手写数字

## 1. 实现方案选择

本作业在 DCGAN 与 DDPM 两种方案中选择 **DCGAN**。原因如下：

1. DCGAN 的模型结构和训练流程更简单，适合快速完成端到端训练。
2. MNIST 图像分辨率较低，使用较小的卷积生成器和判别器即可得到可视化效果。
3. DCGAN 只需要一次对抗训练流程，而 DDPM 需要噪声调度、去噪网络、采样循环等更多组件。

## 2. 数据集

使用 MNIST 数据集。训练时对图像做如下预处理：

```python
transforms.ToTensor()
transforms.Normalize((0.5,), (0.5,))
```

因此训练输入范围为 `[-1, 1]`，与生成器输出层 `Tanh()` 的范围一致。

## 3. 模型结构

### 3.1 Generator

生成器输入为随机噪声 `z ∈ R^{100×1×1}`，输出为 `1×28×28` 的灰度图像。

主要结构：

1. `ConvTranspose2d(100, 128, kernel_size=7)`：生成 `128×7×7` 特征图。
2. `ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)`：上采样到 `64×14×14`。
3. `ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1)`：上采样到 `1×28×28`。
4. 输出层使用 `Tanh()`。

### 3.2 Discriminator

判别器输入为 `1×28×28` 图像，输出为该图像属于真实样本的概率。

主要结构：

1. `Conv2d(1, 64, kernel_size=4, stride=2, padding=1)`：降采样到 `64×14×14`。
2. `Conv2d(64, 128, kernel_size=4, stride=2, padding=1)`：降采样到 `128×7×7`。
3. `Conv2d(128, 1, kernel_size=7)`：输出单个概率值。
4. 激活函数使用 `LeakyReLU`，输出层使用 `Sigmoid()`。

## 4. 训练方法

训练目标为标准 GAN 的二分类交叉熵损失：

- 判别器最大化 `log(D(x)) + log(1 - D(G(z)))`。
- 生成器最大化 `log(D(G(z)))`。

优化器使用 Adam：

```text
learning rate = 0.0002
beta1 = 0.5
beta2 = 0.999
batch size = 128
epochs = 10
```

运行命令：

```bash
python -m dcgan_mnist.train --epochs 10 --batch-size 128 --fid-samples 5000
```

## 5. FID 评价指标

使用 FID，即 Fréchet Inception Distance，衡量真实图像分布与生成图像分布之间的距离。

由于 MNIST 是 `1×28×28` 灰度图，而 Inception 网络需要 `3×299×299` 输入，本项目在计算 FID 时做如下转换：

1. 将灰度图复制为 3 通道。
2. 将图像 resize 到 `299×299`。
3. 将像素转换为 `uint8` 的 `[0, 255]` 范围。
4. 使用 `torchmetrics.image.fid.FrechetInceptionDistance` 计算 FID。

运行命令：

```bash
python -m dcgan_mnist.fid \
  --checkpoint outputs/dcgan_mnist/checkpoints/generator_final.pt \
  --num-samples 5000
```

最终 FID 会保存到：

```text
outputs/dcgan_mnist/fid_result.json
outputs/dcgan_mnist/metrics.json
```

## 6. 结果文件

训练完成后会生成：

1. `outputs/dcgan_mnist/checkpoints/generator_final.pt`：生成器权重。
2. `outputs/dcgan_mnist/samples/epoch_*.png`：每轮训练后的生成图像。
3. `outputs/dcgan_mnist/generated_grid.png`：最终生成图像网格。
4. `outputs/dcgan_mnist/metrics.json`：训练配置、耗时和 FID。
5. `outputs/dcgan_mnist/fid_result.json`：FID 详细结果。

## 7. 结论

本项目基于 PyTorch 实现了一个完整的 DCGAN 生成模型，能够在 MNIST 数据集上完成端到端训练，并使用 FID 作为生成质量评价指标。该实现结构清晰、依赖简单，适合作为生成模型课程作业提交。
