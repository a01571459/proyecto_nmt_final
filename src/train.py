"""Bucle de entrenamiento generico para A/B/C con checkpoints persistentes (Drive) y reanudacion.

Solo se usa train (gradientes) y validation (loss, early stopping, seleccion de epoca).
`test_pairs` NO aparece en este modulo.
"""
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from .data import PAD


def set_seed(seed=23):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --- Persistencia (misma interfaz que sugiere el enunciado) -------------------------
def save_experiment(model, optimizer, history, model_name, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
                "history": history}, os.path.join(save_dir, f"{model_name}.pt"))
    with open(os.path.join(save_dir, f"{model_name}_history.json"), "w") as f:
        json.dump(history, f, indent=1)
    print(f"Checkpoint guardado: {model_name}.pt")


def load_experiment(model, model_name, save_dir, device="cuda"):
    ckpt = torch.load(os.path.join(save_dir, f"{model_name}.pt"), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt["history"]


def _forward_loss(model, batch, criterion, device):
    src, lens, tin, tout = (x.to(device) for x in batch)
    logits, _ = model(src, lens, tin)
    return criterion(logits.reshape(-1, logits.size(-1)).float(), tout.reshape(-1))


@torch.no_grad()
def evaluate_loss(model, loader, device="cuda"):
    """Cross-Entropy media por token (ignora <pad>). Devuelve (loss, n_tokens)."""
    model.eval()
    crit = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    total, n = 0.0, 0
    for batch in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            total += _forward_loss(model, batch, crit, device).item()
        n += (batch[3] != PAD).sum().item()
    return total / n


def fit(model, name, train_loader, val_loader, save_dir, lr=1e-3, epochs=30, patience=5,
        warmup_steps=0, weight_decay=0.0, clip=1.0, device="cuda"):
    """Entrena con Adam. Guarda al terminar CADA epoca:
         {name}_last.pt -> estado completo para reanudar tras desconexion de Colab
         {name}.pt      -> mejor modelo segun val_loss (+ historial)
    """
    os.makedirs(save_dir, exist_ok=True)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup_steps) if warmup_steps else 1.0)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    crit = nn.CrossEntropyLoss(ignore_index=PAD)          # CE pura (sin label smoothing)
    hist = {"train_loss": [], "val_loss": [], "epoch_time": [], "best_epoch": None, "config":
            dict(lr=lr, epochs=epochs, patience=patience, warmup_steps=warmup_steps, params=count_params(model))}
    best, bad, start = float("inf"), 0, 0

    last = os.path.join(save_dir, f"{name}_last.pt")
    if os.path.exists(last):                                  # reanudar
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        hist, best, bad, start = ck["history"], ck["best"], ck["bad"], len(ck["history"]["train_loss"])
        print(f"[{name}] reanudando desde la epoca {start}")
        if bad >= patience or start >= epochs:
            print(f"[{name}] entrenamiento ya concluido; se omite")
            return hist

    for ep in range(start, epochs):
        model.train()
        if device == "cuda":
            torch.cuda.synchronize()
        t0, tot, ntok = time.time(), 0.0, 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = _forward_loss(model, batch, crit, device)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt); scaler.update(); sched.step()
            n = (batch[3] != PAD).sum().item()
            tot += loss.item() * n; ntok += n
        if device == "cuda":
            torch.cuda.synchronize()
        hist["epoch_time"].append(time.time() - t0)
        hist["train_loss"].append(tot / ntok)                 # promedio por token durante la epoca
        hist["val_loss"].append(evaluate_loss(model, val_loader, device))
        v = hist["val_loss"][-1]
        improved = v < best
        if improved:
            best, bad, hist["best_epoch"] = v, 0, ep + 1
            save_experiment(model, opt, hist, name, save_dir)
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "history": hist, "best": best, "bad": bad}, last)
        print(f"[{name}] ep {ep+1:02d} | train {hist['train_loss'][-1]:.4f} | val {v:.4f} | "
              f"{hist['epoch_time'][-1]:.1f}s {'*' if improved else ''}")
        if bad >= patience:
            print(f"[{name}] early stopping (val_loss sin mejorar {patience} epocas)")
            break
    with open(os.path.join(save_dir, f"{name}_history.json"), "w") as f:
        json.dump(hist, f, indent=1)
    return hist
