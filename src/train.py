"""
Training loop for the Siamese face-verification model.

Features
--------
- Differential learning rates: low LR for backbone, higher for head
- Linear warmup then cosine annealing LR schedule
- Gradient clipping (prevents exploding gradients)
- Early stopping on validation accuracy
- Best-model checkpoint saved to models_saved/
- Per-epoch history returned for plotting
"""

import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
)
from tqdm import tqdm

from src.losses import CombinedLoss


# ──────────────────────────────── one epoch ───────────────────────────────────

def _run_epoch(model, loader, criterion, optimizer, device, is_train):
    model.train(is_train)
    total_loss = 0.0
    correct = 0
    n_samples = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for img1, img2, labels in tqdm(
            loader, leave=False, desc="train" if is_train else "val"
        ):
            img1 = img1.to(device, non_blocking=True)
            img2 = img2.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            emb1 = model.get_embedding(img1)
            emb2 = model.get_embedding(img2)

            diff = torch.abs(emb1 - emb2)
            product = emb1 * emb2
            combined = torch.cat([emb1, emb2, diff, product], dim=1)
            pred = model.classifier(combined)

            loss = criterion(pred, emb1, emb2, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * len(labels)
            predicted = (pred >= 0.5).float()
            correct += (predicted == labels).sum().item()
            n_samples += len(labels)

    return total_loss / n_samples, correct / n_samples


# ──────────────────────────────── main train fn ───────────────────────────────

def train(
    model,
    train_loader,
    val_loader,
    num_epochs: int = 30,
    lr_backbone: float = 5e-5,
    lr_head: float = 5e-4,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 2,
    patience: int = 7,
    save_path: str = "models_saved/best_model.pt",
    alpha: float = 0.7,
    label_smoothing: float = 0.1,
    device: str = "cpu",
):
    """
    Full training loop with scheduler, early stopping, and checkpointing.

    Returns
    -------
    history : dict with keys train_loss, val_loss, train_acc, val_acc
    """
    model.to(device)

    criterion = CombinedLoss(alpha=alpha, smoothing=label_smoothing)

    optimizer = AdamW(
        model.param_groups(lr_backbone, lr_head),
        weight_decay=weight_decay,
    )

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=num_epochs - warmup_epochs,
        eta_min=1e-7,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [],  "val_acc": [],
    }
    best_val_acc = 0.0
    best_weights = None
    patience_counter = 0

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"\nTraining on {device.upper()} | "
        f"epochs={num_epochs} | "
        f"batch={train_loader.batch_size}\n"
        f"{'-' * 55}"
    )

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        tr_loss, tr_acc = _run_epoch(
            model, train_loader, criterion, optimizer, device, True
        )
        vl_loss, vl_acc = _run_epoch(
            model, val_loader, criterion, optimizer, device, False
        )

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{num_epochs} | "
            f"LR: {current_lr:.2e} | "
            f"Train loss: {tr_loss:.4f}  acc: {tr_acc:.4f} | "
            f"Val loss: {vl_loss:.4f}  acc: {vl_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
            torch.save(best_weights, save_path)
            print(
                f"  >> New best val acc: {best_val_acc:.4f}"
                f" -> saved to {save_path}"
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(
                    f"\nEarly stopping at epoch {epoch} "
                    f"(no improvement for {patience} epochs)"
                )
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    print(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")
    return history
