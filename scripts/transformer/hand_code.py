import torch
import torch.nn as nn

class TokenEmbedding(nn.embedding):
    def __init__(self, vocab_size, d_model):
        super().__init__(vocab_size, d_model, padding_idx=1)


class PositionalEmbedding(nn.Module):
    def __init__(self, maxlen, d_model, device):
        self.encoding = torch.zeros(maxlen, d_model, device=device)
        self.encoding.requires_grad_(False)

        pos = torch.arange(maxlen, device=device, dtype=torch.float).unsqueeze(1)
        _2i = torch.arange(0, d_model, 2, device=device, dtype=torch.float)

        self.encoding[0::2, :] = torch.sin(pos / (10000 ** (_2i/d_model)))
        self.encoding[1::2, :] = torch.cos(pos / (10000 ** (_2i/d_model)))

    def forward(self, x):
        seq_len = x.shape(1)
        return self.encoding[:seq_len, :]
