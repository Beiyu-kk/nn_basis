import math

import torch
import torch.nn as nn


class CrossAttention(nn.Module):
    def __init__(self, n_head, d_model) -> None:
        super(CrossAttention, self).__init__()

        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")

        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head

        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.w_combine = nn.Linear(d_model, d_model)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q, k, v, mask=None):
        batch_size, q_len, q_dim = q.shape
        k_batch_size, kv_len, k_dim = k.shape
        v_batch_size, v_len, v_dim = v.shape

        q = self.wq(q)
        k = self.wk(k)
        v = self.wv(v)

        q = q.view(batch_size, q_len, self.n_head, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(batch_size, kv_len, self.n_head, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(batch_size, kv_len, self.n_head, self.head_dim).permute(0, 2, 1, 3)

        score = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)

        if mask is not None:
            mask = mask.to(device=score.device)
            score = score.masked_fill(mask == 0, float("-inf"))

        context = self.softmax(score) @ v
        context = (
            context.permute(0, 2, 1, 3)
            .contiguous()
            .view(batch_size, q_len, self.d_model)
        )

        output = self.w_combine(context)
        return output


if __name__ == "__main__":
    q = torch.randn(2, 16, 512)
    k = torch.randn(2, 32, 512)
    v = torch.randn(2, 32, 512)

    attention = CrossAttention(8, 512)
    output = attention(q, k, v)
    print(output.shape)
