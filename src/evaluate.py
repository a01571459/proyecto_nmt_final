"""Evaluacion FINAL sobre test_pairs + graficas. Es el unico lugar donde se toca test."""
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import sacrebleu
import torch

from .data import EOS, PAD, decode, encode, normalize
from .train import evaluate_loss


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


# --- Traduccion -------------------------------------------------------------------
def _batch_src(sentences, eng_word2idx, device):
    ids = [encode(s, eng_word2idx) for s in sentences]
    lens = torch.tensor([len(i) for i in ids])
    src = torch.zeros(len(ids), int(lens.max()), dtype=torch.long)
    for i, x in enumerate(ids):
        src[i, : len(x)] = torch.tensor(x)
    return src.to(device), lens.to(device)


@torch.no_grad()
def translate_scratch(model, sentences, eng_word2idx, spa_idx2word, device="cuda", batch_size=64, max_len=100):
    model.eval().to(device)
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i].split()))  # menos padding
    out = [None] * len(sentences)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        src, lens = _batch_src([sentences[i] for i in idx], eng_word2idx, device)
        ids, _ = model.greedy_decode(src, lens, max_len=max_len)
        for i, row in zip(idx, ids.cpu()):
            out[i] = decode(row, spa_idx2word)
    return out


@torch.no_grad()
def translate_hf(model, tok, sentences, device="cuda", batch_size=64, num_beams=1, max_len=128):
    model.eval().to(device)
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i].split()))
    out = [None] * len(sentences)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([sentences[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to(device)
        gen = model.generate(**enc, num_beams=num_beams, max_new_tokens=max_len)
        for i, text in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = text
    return out


# --- BLEU simetrico (regla 3): MISMA normalize() en hipotesis y referencias --------
def bleu(hyps, refs):
    h = [normalize(x) for x in hyps]
    r = [normalize(x) for x in refs]
    return sacrebleu.corpus_bleu(h, [r]).score


def bleu_by_length(hyps, refs, srcs, mid=(8, 18)):
    """Corte por numero de palabras de la oracion fuente (ingles). Devuelve global, medias, largas, n."""
    lens = np.array([len(s.split()) for s in srcs])
    m = [i for i, l in enumerate(lens) if mid[0] <= l <= mid[1]]
    g = [i for i, l in enumerate(lens) if l > mid[1]]
    pick = lambda ix: ([hyps[i] for i in ix], [refs[i] for i in ix])
    return {"global": bleu(hyps, refs),
            "medium": bleu(*pick(m)) if m else float("nan"),
            "long": bleu(*pick(g)) if g else float("nan"),
            "n_medium": len(m), "n_long": len(g)}


# --- Latencia ----------------------------------------------------------------------
def latency_ms(fn, sentences, n=100, warmup=5, device="cuda"):
    """ms por oracion, batch=1, decodificacion greedy. fn(list_of_one_sentence)->list."""
    for s in sentences[:warmup]:
        fn([s])
    _sync(device)
    t0 = time.time()
    for s in sentences[:n]:
        fn([s])
    _sync(device)
    return (time.time() - t0) / n * 1000


def perplexity(loss):
    return math.exp(loss)


# --- Graficas ----------------------------------------------------------------------
def plot_learning_curves(histories, path=None):
    """histories: {titulo: history}. Cuadricula 2x2 Train vs Val con marca de la mejor epoca."""
    n = len(histories)
    cols = 2
    fig, axes = plt.subplots(math.ceil(n / cols), cols, figsize=(11, 4 * math.ceil(n / cols)), squeeze=False)
    for ax, (title, h) in zip(axes.flat, histories.items()):
        ep = np.arange(1, len(h["train_loss"]) + 1)
        ax.plot(ep, h["train_loss"], "o-", label="Train", ms=3)
        ax.plot(ep, h["val_loss"], "s-", label="Validation", ms=3)
        if h.get("best_epoch"):
            b = h["best_epoch"]
            ax.axvline(b, ls="--", c="gray", lw=1)
            ax.annotate(f"mejor val\nep {b}", (b, h["val_loss"][b - 1]), textcoords="offset points",
                        xytext=(8, 12), fontsize=8)
        ax.set_title(title); ax.set_xlabel("Epoca"); ax.set_ylabel("Cross-Entropy"); ax.grid(alpha=.3); ax.legend()
    for ax in axes.flat[n:]:
        ax.axis("off")
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()


def plot_attention(attn, src_tokens, tgt_tokens, title="", path=None, ax=None):
    """attn: (T_tgt, S_src) -> mapa de calor de alpha_ij."""
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(0.55 * len(src_tokens) + 3, 0.45 * len(tgt_tokens) + 2))
    im = ax.imshow(attn, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(src_tokens))); ax.set_xticklabels(src_tokens, rotation=90)
    ax.set_yticks(range(len(tgt_tokens))); ax.set_yticklabels(tgt_tokens)
    ax.set_xlabel("Entrada (ingles)"); ax.set_ylabel("Salida (espanol)"); ax.set_title(title)
    if own:
        plt.colorbar(im, ax=ax, fraction=0.046)
        plt.tight_layout()
        if path:
            plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.show()


@torch.no_grad()
def get_attention(model, sentence, eng_word2idx, spa_idx2word, kind, device="cuda", layer=-1):
    """Devuelve (attn[T,S], src_tokens, tgt_tokens). kind='lstm' -> alpha del Modelo A;
    kind='transformer' -> cross-attention de la capa `layer`, promediada sobre cabezas."""
    model.eval().to(device)
    src, lens = _batch_src([sentence], eng_word2idx, device)
    ids, attn = model.greedy_decode(src, lens, max_len=100)
    ids = ids[0].cpu().tolist()
    T = ids.index(EOS) + 1 if EOS in ids else len(ids)
    if kind == "lstm":
        a = attn[0, :T].cpu().numpy()
    else:
        a = attn[layer][0].mean(0)[:T].cpu().numpy()
    tgt = [spa_idx2word.get(i, "<unk>") if i != EOS else "<eos>" for i in ids[:T]]
    src_ids = src[0].cpu().tolist()
    return a, src_ids, tgt


def src_tokens_from_ids(src_ids, eng_idx2word):
    return [eng_idx2word.get(i, "<unk>") if i != EOS else "<eos>" for i in src_ids if i != PAD]


def diagnose(name, h):
    """Resumen textual de convergencia / sobreajuste a partir del historial."""
    tr, va, b = h["train_loss"], h["val_loss"], h["best_epoch"]
    gap_b, gap_end = va[b - 1] - tr[b - 1], va[-1] - tr[-1]
    verdict = ("sobreajuste: val sube mientras train baja" if va[-1] > va[b - 1] + 0.02 and len(va) > b
               else "sin sobreajuste claro dentro de las epocas corridas")
    return (f"{name}: mejor epoca={b}/{len(va)} | val_min={va[b-1]:.3f} | gap(val-train) en mejor={gap_b:.3f}, "
            f"al final={gap_end:.3f} | {verdict}")
