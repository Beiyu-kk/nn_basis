from nn_basis.transformer.model import MultiHeadAttention
import torch

if __name__ == "__main__":
    x = torch.randn(128, 64, 512)
    attn = MultiHeadAttention(8, 512)
    output = attn(x, x, x)
    print(output, output.shape)
