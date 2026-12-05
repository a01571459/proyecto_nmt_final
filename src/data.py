"""Preprocesamiento, vocabularios (SOLO desde train) y DataLoaders para los modelos A, B y C.

El bloque de descarga/filtrado/particion (Seccion 3 del enunciado) vive, literal,
en el notebook. Aqui solo se consume `train_pairs`, `val_pairs`, `test_pairs`.
"""
import re
import unicodedata
from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

PAD, UNK, SOS, EOS = 0, 1, 2, 3
SPECIALS = ["<pad>", "<unk>", "<sos>", "<eos>"]
MAX_LEN = 80  # truncado de seguridad (el maximo real en espanol es 68 palabras)

_PUNCT = re.compile(r"[^\w\s]|_")


def normalize(text: str) -> str:
    """Minusculas + sin acentos + sin puntuacion. SE USA IDENTICA en train, en las
    predicciones de los 4 modelos y en las referencias de test (regla 3, BLEU simetrico)."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


def tokenize(text: str):
    return normalize(text).split()


def build_vocab(sentences, min_freq: int = 2):
    """word2idx construido unicamente a partir de las oraciones recibidas (train)."""
    counter = Counter(tok for s in sentences for tok in tokenize(s))
    word2idx = {tok: i for i, tok in enumerate(SPECIALS)}
    for tok, c in counter.most_common():
        if c >= min_freq:
            word2idx[tok] = len(word2idx)
    idx2word = {i: w for w, i in word2idx.items()}
    return word2idx, idx2word


def oov_rate(sentences, word2idx):
    toks = [t for s in sentences for t in tokenize(s)]
    return sum(t not in word2idx for t in toks) / max(len(toks), 1)


def encode(text, word2idx, add_sos=False, add_eos=True, max_len=MAX_LEN):
    ids = [word2idx.get(t, UNK) for t in tokenize(text)][:max_len]
    if add_sos:
        ids = [SOS] + ids
    if add_eos:
        ids = ids + [EOS]
    return ids


def decode(ids, idx2word):
    words = []
    for i in ids:
        i = int(i)
        if i == EOS:
            break
        if i in (PAD, SOS):
            continue
        words.append(idx2word.get(i, "<unk>"))
    return " ".join(words)


class PairDataset(Dataset):
    def __init__(self, pairs, eng_word2idx, spa_word2idx):
        self.src = [encode(en, eng_word2idx) for en, _ in pairs]
        # decoder: entrada = <sos> y_1..y_n ; objetivo = y_1..y_n <eos>
        self.tgt_in = [encode(es, spa_word2idx, add_sos=True, add_eos=False) for _, es in pairs]
        self.tgt_out = [encode(es, spa_word2idx) for _, es in pairs]

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        return self.src[i], self.tgt_in[i], self.tgt_out[i]


def collate(batch):
    src, tin, tout = zip(*batch)
    lens = torch.tensor([len(s) for s in src])
    f = lambda seqs: pad_sequence([torch.tensor(s) for s in seqs], batch_first=True, padding_value=PAD)
    return f(src), lens, f(tin), f(tout)


def make_loader(pairs, eng_word2idx, spa_word2idx, batch_size=64, shuffle=False, seed=23):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(PairDataset(pairs, eng_word2idx, spa_word2idx), batch_size=batch_size,
                      shuffle=shuffle, collate_fn=collate, generator=g if shuffle else None)
