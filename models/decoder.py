import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]

class TransformerCaptionDecoder(nn.Module):
    """
    Transformer decoder that attends to image features as memory.
    Expects:
      - memory: (batch, src_len, d_model)
      - tgt tokens: (batch, tgt_len)
    """
    def __init__(self, vocab_size, d_model=512, nhead=8, num_layers=6, dim_feedforward=2048, dropout=0.1, max_len=64, pad_idx=0):
        super().__init__()
        self.d_model = d_model
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_linear = nn.Linear(d_model, vocab_size)

    def forward(self, tgt_tokens, memory, tgt_mask=None, memory_key_padding_mask=None):
        """
        tgt_tokens: (batch, tgt_len)
        memory: (batch, src_len, d_model)  -- image features projected to d_model
        """
        x = self.token_emb(tgt_tokens) * math.sqrt(self.d_model)  # (batch, tgt_len, d_model)
        x = self.pos_enc(x)
        out = self.transformer_decoder(tgt=x, memory=memory, tgt_mask=tgt_mask, memory_key_padding_mask=memory_key_padding_mask)
        logits = self.output_linear(out)  # (batch, tgt_len, vocab_size)
        return logits

    def generate_square_subsequent_mask(self, sz, device):
        mask = torch.triu(torch.full((sz, sz), float('-inf')), diagonal=1).to(device)
        return mask
