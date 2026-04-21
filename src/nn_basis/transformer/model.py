# 导入四个库
import torch
import torch.nn as nn
import math


class TokenEmbedding(nn.Embedding):
    """
    Transformer 中使用的正弦余弦位置编码层。

    该类会根据最大序列长度和模型维度，预先生成一个固定的位置编码矩阵。
    偶数维度使用 sin 函数，奇数维度使用 cos 函数。位置编码不参与训练，
    主要用于让 Transformer 感知 token 在序列中的位置信息。

    该类继承自 nn.Embedding(num_embeddings, embedding_dim) 
    num_embeddings 是词汇表大小
    embedding_dim 是token维度

    Args:
        vocab_size (int): token词汇表的大小，即有多少种合法的token。
        d_model (int): 词向量或隐藏状态的维度。
        device (torch.device or str): 张量所在设备，例如 "cpu" 或 "cuda"。

    """
    def __init__(self, vocab_size, d_model):
        # padding_idx=1 指的是将1设定为补位符号，当token的位数不够，用1补齐到d_model长度
        super().__init__(vocab_size, d_model, padding_idx=1)


class PositionalEmbedding(nn.Module):
    """
    Transformer 的位置编码，用于赋予token位置信息。

    Args:
        maxlen (int): 一句话中的token数量最大值。
        d_model (int): token的维度。
    """
    def __init__(self, maxlen, d_model, device="cpu"):
        super().__init__()
        # 先使用torch.zeros预设好整个矩阵的形状，并取消该矩阵的梯度回传更新
        self.encoding = torch.zeros(maxlen, d_model, device=device)
        self.encoding.requires_grad_(False)

        # 分别定义pos向量和_2i向量
        pos = torch.arange(0, maxlen, device=device).float().unsqueeze(1)
        _2i = torch.arange(0, d_model, 2, device=device).float()

        # 利用torch的向量广播机制，进行除法
        self.encoding[:, 0::2] = torch.sin(pos / (10000 ** (_2i/d_model)))
        self.encoding[:, 1::2] = torch.cos(pos / (10000 ** (_2i/d_model)))

    def forward(self, x):
        seq_len = x.shape[1]
        return self.encoding[:seq_len, :]


class TransformerEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_len, drop_prob, device):
        super(TransformerEmbedding, self).__init__()
        self.tok_emb = TokenEmbedding(vocab_size, d_model)
        self.pos_emb = PositionalEmbedding(d_model, max_len, device)
        self.drop_out = nn.Dropout(p=drop_prob)

    def forward(self, x):
        tok_emb = self.tok_emb(x)
        pos_emb = self.pos_emb(x)
        return self.drop_out(tok_emb + pos_emb)


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-10):
        super(LayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps
    
    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        out = (x - mean) / torch.sqrt(var + self.eps)
        out = self.gamma * out + self.beta
        return out


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, hidden, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# 编写多头注意力类，继承nn.Module
class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, d_model) -> None:
        # 继承属性
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.n_head = n_head
        # 四个w矩阵
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.w_combine = nn.Linear(d_model, d_model)
        # 一个softmax矩阵
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q, k, v):
        # 定义维度及 q k v
        batch_size, seq_len, dimension = q.shape
        n_d = self.d_model // self.n_head
        q, k, v = self.wq(q), self.wk(k), self.wv(v)
        
        # 拆分多头
        q = q.view(batch_size, seq_len, self.n_head, n_d).permute(0, 2, 1, 3)
        v = v.view(batch_size, seq_len, self.n_head, n_d).permute(0, 2, 1, 3)
        k = k.view(batch_size, seq_len, self.n_head, n_d).permute(0, 2, 1, 3)

        score = q @ k.transpose(-1, -2) / math.sqrt(n_d)
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=bool))
        score = score.masked_fill(mask==0, float("-inf"))
        context = self.softmax(score) @ v

        context = context.permute(0,2,1,3).contiguous().view(batch_size, seq_len, dimension)

        output = self.w_combine(context)
        return output


if __name__ == "__main__":
    pos_emb = PositionalEmbedding(100, 512, "cuda")
    
