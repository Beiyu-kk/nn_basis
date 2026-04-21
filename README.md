# nn-basis

`nn-basis` 是一个以学习和手写实现为主的神经网络基础仓库，用来整理常见模块的最小实现、结构理解和实验脚本。当前内容主要围绕 MLP、矩阵乘法、Transformer 注意力机制等基础组件展开，适合作为个人练习、课堂配套代码或后续扩展更完整模型的起点。

## 项目目标

- 用尽量直观的代码理解神经网络中的核心模块。
- 通过手写实现熟悉张量形状变化、前向传播和训练流程。
- 把 notebook、脚本和源码模块放在同一个仓库里，方便边学边改。

## 当前内容

### 1. 基础神经网络模块

- [src/nn_basis/nn/matrix_multiply.py](/e:/master_degree/project/0.VLA/nn-basis/src/nn_basis/nn/matrix_multiply.py)
  使用纯 Python 列表实现矩阵乘法，适合从最基础的线性代数视角理解计算过程。
- [src/nn_basis/nn/mlp.py](/e:/master_degree/project/0.VLA/nn-basis/src/nn_basis/nn/mlp.py)
  包含一个简单的 MLP 回归示例，带有数据构造、训练循环和预测输出，可直接运行观察损失下降过程。

### 2. Transformer 相关模块

- [src/nn_basis/transformer/model.py](/e:/master_degree/project/0.VLA/nn-basis/src/nn_basis/transformer/model.py)
  当前集中放置了 `TokenEmbedding`、`PositionalEmbedding`、`TransformerEmbedding`、`LayerNorm`、`PositionwiseFeedForward`、`MultiHeadAttention` 等基础组件。
- [src/nn_basis/transformer/cross_attention.py](/e:/master_degree/project/0.VLA/nn-basis/src/nn_basis/transformer/cross_attention.py)
  提供了一个独立的 Cross Attention 实现，用于理解 Query 和 Key/Value 序列长度不同时的注意力计算。
- [scripts/transformer/mta_test.py](/e:/master_degree/project/0.VLA/nn-basis/scripts/transformer/mta_test.py)
  用随机张量测试多头注意力模块的输出形状。
- [scripts/transformer/hand_code.py](/e:/master_degree/project/0.VLA/nn-basis/scripts/transformer/hand_code.py)
  用于手写和草稿式整理 Transformer 相关实现。

### 3. Notebook

- [Transformer-Encoder-Decoder.ipynb](/e:/master_degree/project/0.VLA/nn-basis/Transformer-Encoder-Decoder.ipynb)
  用于配合代码学习 Transformer Encoder-Decoder 结构。

### 4. 预留目录

- `src/nn_basis/diffusion/`
- `src/nn_basis/flow_matching/`

这两个目录目前还没有放入正式实现，可以理解为后续扩展方向的占位。

## 项目结构

```text
nn-basis/
├─ src/
│  └─ nn_basis/
│     ├─ nn/
│     ├─ transformer/
│     ├─ diffusion/
│     └─ flow_matching/
├─ scripts/
│  ├─ nn/
│  └─ transformer/
├─ Transformer-Encoder-Decoder.ipynb
├─ pyproject.toml
└─ README.md
```

## 环境要求

- Python 3.12 及以上
- 推荐使用 `uv` 管理环境和依赖

当前 `pyproject.toml` 中声明的主要依赖包括：

- `torch`
- `torchvision`
- `torchaudio`
- `jax`

## 安装方式

```bash
uv sync
```

如果你已经有可用的 Python 环境，也可以按自己的习惯安装依赖，但当前仓库默认围绕 `uv` 组织。

## 运行示例

### 运行 MLP 示例

```bash
uv run python src/nn_basis/nn/mlp.py
```

这个脚本会打印训练过程中的损失，以及几个样本点的预测结果。

### 运行多头注意力测试

```bash
uv run python scripts/transformer/mta_test.py
```

这个脚本会随机生成输入张量，并打印 `MultiHeadAttention` 的输出及其形状。

## 适合谁

- 正在学习神经网络和 Transformer 基础概念的同学
- 想把论文公式和 PyTorch 代码对应起来的人
- 需要一个轻量仓库反复实验模块实现的人

## 当前状态说明

这个仓库目前更偏学习型和实验型，代码结构还在逐步整理中。部分模块已经可以直接运行，部分文件仍然属于手写草稿或后续扩展预留，因此接口、命名和目录组织后面还可能继续调整。
