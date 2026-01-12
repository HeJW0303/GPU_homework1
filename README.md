# GPU 架构与编程大作业 1（2025 秋季｜中国科学院大学）

本仓库为 2025 年秋季中国科学院大学《GPU架构与编程》课程**大作业 1**的开源提交版本。项目目标是在 GPU 上实现一个用于 FashionMNIST 的**脉冲卷积神经网络（SCNN, Spiking Convolutional Neural Network）**推理程序，并在评测要求的格式下输出**推理耗时与准确率**。

## 1. 仓库内容

- `inference.cu`：CUDA 推理主程序（包含数据读取、权重加载、GPU 推理 kernel 与结果输出）。
- `train.py`：PyTorch + SpikingJelly 训练脚本（训练 SCNN，并导出权重到若干 `*.txt` 文件）。
- `conv1.weight.txt / conv1.bias.txt`、`conv2.weight.txt / conv2.bias.txt`、`fc1.weight.txt / fc1.bias.txt`、`fc2.weight.txt / fc2.bias.txt`、`fc3.weight.txt / fc3.bias.txt`：推理所需的模型参数（由 `train.py` 导出）。

## 2. 模型与算法说明

### 2.1 网络结构（与推理代码一致）

该 SCNN 的结构为：

- 输入：`1×28×28`（FashionMNIST 灰度图，推理端做归一化）
- `Conv1(1→8, 5×5)` → `IF` → `MaxPool(2×2)`
- `Conv2(8→20, 5×5)` → `IF` → `MaxPool(2×2)`
- `Flatten(20×4×4=320)`
- `FC1(320→256)` → `IF`
- `FC2(256→128)` → `IF`
- `FC3(128→10)`（输出 logits）

时间维：推理采用 **T=2 个时间步**，每个时间步执行一次前向传播，并在时间维对输出做累积/平均（与 `train.py` 的 `T_TIMESTEPS=2`/`--timesteps` 对齐）。

### 2.2 脉冲神经元（IF, Integrate-and-Fire）

推理端对 IF 神经元采用“积分-阈值-发放-复位”的离散计算逻辑：

- 将线性/卷积输出累加到膜电位 `Vmem`
- 若 `Vmem >= threshold(=1.0)`，产生 spike（输出 1），并对膜电位进行复位（通过 `Vmem*(1-spike)` 实现）
- 否则输出 0 并保留膜电位

该逻辑在 `inference.cu` 中以专用 kernel 实现，并在卷积层采用 **Conv + IF 融合**方式减少中间读写。

## 3. CUDA 侧关键优化点（inference.cu）

本实现主要围绕“吞吐与访存”做了工程化优化，核心点包括：

1. **Kernel 融合（fused Conv+IF）**：将卷积输出与 IF 神经元更新融合到同一 kernel，减少中间张量写回/读回带来的带宽开销。
2. **Spike 稀疏性利用**：在 Conv2 计算中利用 spike 的 0/1 特性，遇到 0 值直接跳过累加；遇到 1 值用“加权重”替代乘法，减少算术指令。
3. **Pinned Host Memory + CUDA Streams**：使用双 stream（双缓冲）流水并行 H2D/D2H 与计算，通过 `cudaMallocHost` 的 pinned 内存提升 PCIe 传输效率。
4. **FP16/WMMA（Tensor Core）加速全连接层**：在支持的 GPU（`compute capability >= 7.0`）上，将 FC1/FC2 的激活与权重转换为 `half`，并使用 `wmma::mma_sync` 完成矩阵乘；同时把 bias 与 IF 更新融合到 WMMA 输出写回阶段。
5. **Inline PTX 指令**：在部分简单算子（如向量加法）中使用内联 PTX（`add.f32`）减少指令开销。
6. **兼容性回退**：在不支持 WMMA 的设备（例如 `sm_60/sm_61`）上，FC1/FC2 自动回退到普通 GEMM + IF kernel 的实现路径。

## 4. 数据与目录约定

### 4.1 权重文件

运行 `inference_prog` 时，需要在你传入的 `model_dir` 下找到以下文件（即本目录默认满足）：

- `conv1.weight.txt` / `conv1.bias.txt`
- `conv2.weight.txt` / `conv2.bias.txt`
- `fc1.weight.txt` / `fc1.bias.txt`
- `fc2.weight.txt` / `fc2.bias.txt`
- `fc3.weight.txt` / `fc3.bias.txt`

### 4.2 FashionMNIST 原始数据（t10k）

推理默认使用 FashionMNIST 的测试集二进制文件：

- `t10k-images-idx3-ubyte`
- `t10k-labels-idx1-ubyte`

程序会尝试在若干常见位置寻找 `raw` 目录；你也可以显式指定：

- 作为第二个命令行参数：`./inference_prog <model_dir> <fashion_mnist_raw_dir>`
- 或设置环境变量：`FASHION_MNIST_RAW_DIR=/path/to/FashionMNIST/raw`

## 5. 编译与运行

### 5.1 编译（提供的评测命令）

```bash
nvcc inference.cu -o inference_prog -Xcompiler "-O3 -std=c++14" \
  -gencode arch=compute_60,code=sm_60 \
  -gencode arch=compute_61,code=sm_61 \
  -gencode arch=compute_70,code=sm_70 \
  -rdc=true
```

### 5.2 运行

在本目录下（权重文件就在当前目录）：

```bash
./inference_prog .
```

如果需要显式指定 FashionMNIST `raw` 目录：

```bash
./inference_prog . /path/to/FashionMNIST/raw
```

或：

```bash
export FASHION_MNIST_RAW_DIR=/path/to/FashionMNIST/raw
./inference_prog .
```

### 5.3 输出格式

程序输出格式为：

```
<seconds>:<accuracy>
```

其中 `seconds` 为整段推理的 wall time（秒），`accuracy` 为测试集准确率（0~1 之间的小数）。

## 6. 训练脚本（可选）

`train.py` 基于 **PyTorch** 与 **SpikingJelly** 训练相同结构的 SCNN，并在精度提升时导出权重到 `*.txt`，供 `inference.cu` 读取。

示例：

```bash
python3 train.py --epochs 1000 --batch-size 256 --lr 1e-3 --timesteps 2 --data-dir ./data --output-dir .
```

说明：

- 训练集会自动下载到 `--data-dir` 指定目录。
- 导出的权重文件名与 `inference.cu` 读取的文件名一致。

## 7. 复现与注意事项

- 本项目是面向课程评测的工程实现，推理端对目录结构与数据文件有依赖；建议在 README 第 4 节给出的方式显式指定 `raw` 数据目录以便复现。
- 若在 `sm_60/sm_61` 上运行，FC1/FC2 会走非 WMMA 的回退路径；在 `sm_70+` 上可使用 WMMA（Tensor Core）路径获得更高吞吐。
