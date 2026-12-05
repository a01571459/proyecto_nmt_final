"""Modelo D: fine-tuning de Helsinki-NLP/opus-mt-en-es (MarianMT) sobre train_pairs.

Misma politica que A/B/C: train -> gradientes; val -> loss/seleccion; test -> nunca aqui.
"""
import json
import os
import random
import time

import torch
from torch.utils.data import DataLoader
from transformers import MarianMTModel, MarianTokenizer, get_linear_schedule_with_warmup

MODEL_NAME = "Helsinki-NLP/opus-mt-en-es"


def load_marian(device="cuda"):
    tok = MarianTokenizer.from_pretrained(MODEL_NAME)
    model = MarianMTModel.from_pretrained(MODEL_NAME).to(device)
    return tok, model


def _collate(tok, max_len=128):
    def fn(batch):
        en, es = zip(*batch)
        enc = tok(list(en), text_target=list(es), max_length=max_len, truncation=True,
                  padding=True, return_tensors="pt")
        enc["labels"][enc["labels"] == tok.pad_token_id] = -100
        return enc
    return fn


def make_hf_loader(pairs, tok, batch_size=32, shuffle=False, seed=23):
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(pairs, batch_size=batch_size, shuffle=shuffle, collate_fn=_collate(tok),
                      generator=g if shuffle else None)


def apply_freeze(model, mode):
    """mode: None | 'embeddings' | 'encoder' (congelamiento parcial de capas)."""
    if mode in ("embeddings", "encoder"):
        for p in model.model.shared.parameters():
            p.requires_grad = False
    if mode == "encoder":
        for p in model.model.encoder.parameters():
            p.requires_grad = False


@torch.no_grad()
def hf_val_loss(model, loader, device="cuda"):
    """CE media por token-subword (ignora padding = -100)."""
    model.eval()
    tot, n = 0.0, 0
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            out = model(**b)
        k = (b["labels"] != -100).sum().item()
        tot += out.loss.float().item() * k; n += k
    return tot / n


def finetune(name, cfg, train_pairs, val_pairs, save_dir, device="cuda", seed=23):
    """cfg: dict(lr, weight_decay, warmup_ratio, epochs, batch_size, freeze).
    Guarda mejor checkpoint por val_loss (`{name}.pt`) + historial. Epoca 0 = zero-shot."""
    random.seed(seed); torch.manual_seed(seed)
    os.makedirs(save_dir, exist_ok=True)
    tok, model = load_marian(device)
    apply_freeze(model, cfg.get("freeze"))
    tl = make_hf_loader(train_pairs, tok, cfg["batch_size"], shuffle=True, seed=seed)
    vl = make_hf_loader(val_pairs, tok, 64)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total = len(tl) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    hist = {"train_loss": [], "val_loss": [], "epoch_time": [], "best_epoch": None, "config": cfg,
            "params_trainable": sum(p.numel() for p in params),
            "zero_shot_val_loss": hf_val_loss(model, vl, device)}
    print(f"[{name}] zero-shot val_loss = {hist['zero_shot_val_loss']:.4f} | trainable = {hist['params_trainable']:,}")
    best = float("inf")
    for ep in range(cfg["epochs"]):
        model.train()
        if device == "cuda":
            torch.cuda.synchronize()
        t0, tot, n = time.time(), 0.0, 0
        for b in tl:
            b = {k: v.to(device) for k, v in b.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = model(**b).loss
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            k = (b["labels"] != -100).sum().item()
            tot += loss.item() * k; n += k
        if device == "cuda":
            torch.cuda.synchronize()
        hist["epoch_time"].append(time.time() - t0)
        hist["train_loss"].append(tot / n)
        hist["val_loss"].append(hf_val_loss(model, vl, device))
        v = hist["val_loss"][-1]
        if v < best:
            best, hist["best_epoch"] = v, ep + 1
            torch.save({"model_state_dict": model.state_dict(), "history": hist, "config": cfg},
                       os.path.join(save_dir, f"{name}.pt"))
        print(f"[{name}] ep {ep+1} | train {hist['train_loss'][-1]:.4f} | val {v:.4f} | "
              f"{hist['epoch_time'][-1]:.1f}s {'*' if v == best else ''}")
        with open(os.path.join(save_dir, f"{name}_history.json"), "w") as f:
            json.dump(hist, f, indent=1)
    return hist


def load_finetuned(name, save_dir, device="cuda"):
    tok = MarianTokenizer.from_pretrained(MODEL_NAME)
    model = MarianMTModel.from_pretrained(MODEL_NAME)
    ck = torch.load(os.path.join(save_dir, f"{name}.pt"), map_location="cpu")
    model.load_state_dict(ck["model_state_dict"])
    return tok, model.to(device).eval(), ck["history"]
