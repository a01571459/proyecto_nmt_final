"""Modelo A (BiLSTM + atencion Luong producto punto) y Modelos B/C (Transformer desde cero).

Interfaz comun:  model(src, src_lens, tgt_in) -> (logits[B,T,V], attn)
                 model.greedy_decode(src, src_lens, max_len) -> (ids[B,T'], attn)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import EOS, PAD, SOS

NEG = -1e9


# ----------------------------------------------------------------------------------
# Modelo A: BiLSTM encoder + LSTM decoder con atencion dinamica (Luong, producto punto)
# ----------------------------------------------------------------------------------
class BiLSTMAttnSeq2Seq(nn.Module):
    """Encoder bidireccional (hidden H por direccion -> 2H). El decoder tiene hidden 2H, de modo
    que el estado inicial es la concatenacion [h_fwd; h_bwd] y la atencion de producto punto
    h_dec . h_enc_j es dimensionalmente valida.
        alpha_ij = softmax_j(h_dec_i . h_enc_j),  c_i = sum_j alpha_ij h_enc_j
        h~_i = tanh(W [c_i ; h_dec_i]),  p(y_i) = softmax(W_o h~_i)
    """

    def __init__(self, src_vocab, tgt_vocab, emb=256, hidden=256, layers=1, dropout=0.3):
        super().__init__()
        self.layers, self.dec_dim = layers, 2 * hidden
        self.src_emb = nn.Embedding(src_vocab, emb, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab, emb, padding_idx=PAD)
        self.encoder = nn.LSTM(emb, hidden, layers, batch_first=True, bidirectional=True,
                               dropout=dropout if layers > 1 else 0.0)
        self.decoder = nn.LSTM(emb, self.dec_dim, layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0.0)
        self.attn_combine = nn.Linear(2 * self.dec_dim, self.dec_dim)
        self.out = nn.Linear(self.dec_dim, tgt_vocab)
        self.drop = nn.Dropout(dropout)

    def encode(self, src, src_lens):
        packed = pack_padded_sequence(self.drop(self.src_emb(src)), src_lens.cpu(),
                                      batch_first=True, enforce_sorted=False)
        out, (h, c) = self.encoder(packed)
        enc, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))

        def merge(s):  # (layers*2,B,H) -> (layers,B,2H)
            return torch.cat([s[0::2], s[1::2]], dim=-1)

        return enc, (merge(h).contiguous(), merge(c).contiguous())

    def attend(self, dec_out, enc, src_mask):
        scores = torch.bmm(dec_out, enc.transpose(1, 2)).float()          # (B,T,S)
        scores = scores.masked_fill(~src_mask[:, None, :], NEG)           # enmascara <pad>
        alpha = F.softmax(scores, dim=-1)
        ctx = torch.bmm(alpha.to(enc.dtype), enc)
        h_tilde = torch.tanh(self.attn_combine(torch.cat([ctx, dec_out], dim=-1)))
        return self.out(self.drop(h_tilde)), alpha

    def forward(self, src, src_lens, tgt_in):
        enc, state = self.encode(src, src_lens)
        dec_out, _ = self.decoder(self.drop(self.tgt_emb(tgt_in)), state)   # Teacher Forcing
        return self.attend(dec_out, enc, src != PAD)

    @torch.no_grad()
    def greedy_decode(self, src, src_lens, max_len=100):
        enc, state = self.encode(src, src_lens)
        mask = src != PAD
        B = src.size(0)
        tok = torch.full((B, 1), SOS, dtype=torch.long, device=src.device)
        ids, attns, done = [], [], torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            dec_out, state = self.decoder(self.tgt_emb(tok), state)
            logits, alpha = self.attend(dec_out, enc, mask)
            tok = logits.argmax(-1)
            ids.append(tok)
            attns.append(alpha)
            done |= tok.squeeze(1) == EOS
            if done.all():
                break
        return torch.cat(ids, 1), torch.cat(attns, 1)   # (B,T'), (B,T',S)


# ----------------------------------------------------------------------------------
# Modelos B / C: Transformer Encoder-Decoder
# ----------------------------------------------------------------------------------
class PositionalEmbedding(nn.Module):
    """Codificacion sinusoidal. La matriz tiene forma (1, max_seq_len, d_model) y se suma a lo
    largo de la dimension temporal x.size(1): compatible con tensores batch_first=True (B,T,d)."""

    def __init__(self, d_model, max_seq_len=512, dropout=0.1):
        super().__init__()
        pos = torch.arange(max_seq_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_seq_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))        # (1, max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                   # x: (B, T, d_model)
        assert x.dim() == 3 and x.size(1) <= self.pe.size(1) and x.size(2) == self.pe.size(2)
        return self.drop(x + self.pe[:, : x.size(1)])


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, heads, dropout):
        super().__init__()
        assert d_model % heads == 0
        self.h, self.dk = heads, d_model // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d_model, d_model) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v, mask):
        """mask: bool broadcastable a (B,1,Tq,Tk); True = posicion permitida."""
        B, Tq, _ = q.shape
        Tk = k.size(1)
        split = lambda x, T: x.view(B, T, self.h, self.dk).transpose(1, 2)
        Q, K, V = split(self.q(q), Tq), split(self.k(k), Tk), split(self.v(v), Tk)
        scores = (Q @ K.transpose(-2, -1) / math.sqrt(self.dk)).float()
        attn = F.softmax(scores.masked_fill(~mask, NEG), dim=-1)          # (B,h,Tq,Tk)
        out = (self.drop(attn).to(V.dtype) @ V).transpose(1, 2).reshape(B, Tq, -1)
        return self.o(out), attn


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d, h, ff, p, norm_first):
        super().__init__()
        self.sa, self.ff = MultiHeadAttention(d, h, p), FeedForward(d, ff, p)
        self.n1, self.n2, self.drop, self.nf = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(p), norm_first

    def forward(self, x, mask):
        if self.nf:
            y = self.n1(x)
            x = x + self.drop(self.sa(y, y, y, mask)[0])
            return x + self.drop(self.ff(self.n2(x)))
        x = self.n1(x + self.drop(self.sa(x, x, x, mask)[0]))
        return self.n2(x + self.drop(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d, h, ff, p, norm_first):
        super().__init__()
        self.sa, self.ca, self.ff = MultiHeadAttention(d, h, p), MultiHeadAttention(d, h, p), FeedForward(d, ff, p)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop, self.nf = nn.Dropout(p), norm_first

    def forward(self, x, mem, self_mask, cross_mask):
        if self.nf:
            y = self.n1(x)
            x = x + self.drop(self.sa(y, y, y, self_mask)[0])
            a, cross = self.ca(self.n2(x), mem, mem, cross_mask)
            x = x + self.drop(a)
            return x + self.drop(self.ff(self.n3(x))), cross
        x = self.n1(x + self.drop(self.sa(x, x, x, self_mask)[0]))
        a, cross = self.ca(x, mem, mem, cross_mask)
        x = self.n2(x + self.drop(a))
        return self.n3(x + self.drop(self.ff(x))), cross


class TransformerNMT(nn.Module):
    """B: d=128,h=4,ff=512,L=2 | C: d=512,h=8,ff=2048,L=6 (dropout 0.1).
    norm_first=True (Pre-LN) por estabilidad de entrenamiento; False = Post-LN del articulo."""

    def __init__(self, src_vocab, tgt_vocab, d_model=128, heads=4, d_ff=512, layers=2,
                 dropout=0.1, max_seq_len=256, norm_first=True):
        super().__init__()
        self.d = d_model
        self.src_emb = nn.Embedding(src_vocab, d_model, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model, padding_idx=PAD)
        self.pos = PositionalEmbedding(d_model, max_seq_len, dropout)
        self.enc = nn.ModuleList(EncoderLayer(d_model, heads, d_ff, dropout, norm_first) for _ in range(layers))
        self.dec = nn.ModuleList(DecoderLayer(d_model, heads, d_ff, dropout, norm_first) for _ in range(layers))
        self.enc_norm = nn.LayerNorm(d_model) if norm_first else nn.Identity()
        self.dec_norm = nn.LayerNorm(d_model) if norm_first else nn.Identity()
        self.out = nn.Linear(d_model, tgt_vocab)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src):
        mask = (src != PAD)[:, None, None, :]                                # (B,1,1,S)
        x = self.pos(self.src_emb(src) * math.sqrt(self.d))
        for layer in self.enc:
            x = layer(x, mask)
        return self.enc_norm(x), mask

    def decode(self, tgt_in, mem, src_mask):
        T = tgt_in.size(1)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device))[None, None]
        self_mask = causal & (tgt_in != PAD)[:, None, None, :]
        x = self.pos(self.tgt_emb(tgt_in) * math.sqrt(self.d))
        crosses = []
        for layer in self.dec:
            x, c = layer(x, mem, self_mask, src_mask)
            crosses.append(c)
        return self.out(self.dec_norm(x)), crosses

    def forward(self, src, src_lens, tgt_in):
        mem, src_mask = self.encode(src)
        logits, crosses = self.decode(tgt_in, mem, src_mask)
        return logits, crosses            # crosses: lista por capa de (B,h,T,S)

    @torch.no_grad()
    def greedy_decode(self, src, src_lens=None, max_len=100):
        mem, src_mask = self.encode(src)
        B = src.size(0)
        ys = torch.full((B, 1), SOS, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        crosses = None
        for _ in range(max_len):
            logits, crosses = self.decode(ys, mem, src_mask)
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], 1)
            done |= nxt.squeeze(1) == EOS
            if done.all():
                break
        return ys[:, 1:], crosses          # crosses de la ultima iteracion: (B,h,T',S) por capa
