"""
Evaluation utilities for Face Verification.

Provides
────────
• evaluate()         – full metrics on a DataLoader (acc, AUC, EER, F1, CM)
• plot_history()     – train/val loss and accuracy curves
• plot_roc()         – ROC curve with AUC
• plot_confusion()   – confusion matrix heatmap
• plot_threshold()   – accuracy vs. decision threshold
• visualize_pairs()  – grid of pair images with prediction overlay
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    roc_curve,
    auc,
    confusion_matrix,
    classification_report,
    f1_score,
)
from tqdm import tqdm


# ─────────────────────────────── core metrics ─────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device: str = "cpu", threshold: float = 0.5) -> dict:
    """
    Run the model on loader and return a metrics dict.

    Returns
    -------
    dict with keys: accuracy, auc, eer, f1, report, confusion_matrix,
                    all_probs, all_labels
    """
    model.eval()
    all_probs  = []
    all_labels = []

    for img1, img2, labels in tqdm(loader, desc="Evaluating", leave=False):
        img1   = img1.to(device, non_blocking=True)
        img2   = img2.to(device, non_blocking=True)
        probs  = model(img1, img2).cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.numpy())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds  = (all_probs >= threshold).astype(int)

    fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)

    # Equal Error Rate (EER) – threshold where FPR ≈ FNR
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2

    return {
        "accuracy":        accuracy_score(all_labels, all_preds),
        "auc":             roc_auc,
        "eer":             eer,
        "f1":              f1_score(all_labels, all_preds),
        "report":          classification_report(all_labels, all_preds,
                                                 target_names=["Different", "Same"]),
        "confusion_matrix": confusion_matrix(all_labels, all_preds),
        "all_probs":       all_probs,
        "all_labels":      all_labels,
        "fpr":             fpr,
        "tpr":             tpr,
    }


# ─────────────────────────────── plotting ─────────────────────────────────────

def plot_history(history: dict, save_path: str = None):
    """Plot train/val loss and accuracy over epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, metric, title in zip(
        axes,
        [("train_loss", "val_loss"), ("train_acc", "val_acc")],
        ["Loss", "Accuracy"],
    ):
        ax.plot(metric[0], data=history, label="Train", linewidth=2)
        ax.plot(metric[1], data=history, label="Val",   linewidth=2, linestyle="--")
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.suptitle("Training History", fontsize=15, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_roc(metrics: dict, model_name: str = "Siamese Network", save_path: str = None):
    """Plot ROC curve."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(
        metrics["fpr"], metrics["tpr"],
        lw=2, label=f'{model_name}  (AUC = {metrics["auc"]:.4f})'
    )
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", fontsize=14)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_confusion(metrics: dict, save_path: str = None):
    """Plot confusion matrix heatmap."""
    cm   = metrics["confusion_matrix"]
    norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, data, fmt, title in zip(
        axes,
        [cm, norm],
        ["d", ".2%"],
        ["Counts", "Normalised"],
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues", ax=ax,
            xticklabels=["Different", "Same"],
            yticklabels=["Different", "Same"],
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {title}", fontsize=13)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_threshold(metrics: dict, save_path: str = None):
    """Plot accuracy across decision thresholds to find the optimal cut-off."""
    probs  = metrics["all_probs"]
    labels = metrics["all_labels"]

    thresholds = np.linspace(0.1, 0.9, 81)
    accs = [accuracy_score(labels, (probs >= t).astype(int)) for t in thresholds]

    best_t   = thresholds[np.argmax(accs)]
    best_acc = max(accs)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, accs, linewidth=2)
    ax.axvline(best_t, color="red", linestyle="--",
               label=f"Best threshold = {best_t:.2f}  (acc = {best_acc:.4f})")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs. Decision Threshold", fontsize=13)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

    return best_t


def visualize_pairs(
    model,
    df: pd.DataFrame,
    data_path: str,
    device: str = "cpu",
    n: int = 8,
    model_type: str = "vgg",
    features_dict: dict = None,
    seed: int = 42,
    save_path: str = None,
):
    """
    Show n random image pairs with predicted label, probability and ground truth.
    Works both for the Siamese model and for baseline sklearn models.
    """
    from src.dataset import get_transforms

    transform = get_transforms("val")
    np.random.seed(seed)
    indices = np.random.choice(len(df), n, replace=False)

    fig = plt.figure(figsize=(18, 3.5 * n))
    gs  = fig.add_gridspec(n, 3, width_ratios=[1, 0.4, 1], hspace=0.6, wspace=0.4)

    def load_img(rel_path):
        if rel_path.startswith("faces/"):
            rel_path = rel_path[len("faces/"):]
        return Image.open(os.path.join(data_path, rel_path)).convert("RGB")

    model.eval() if hasattr(model, "eval") else None

    for row_i, idx in enumerate(indices):
        row    = df.iloc[idx]
        img1p  = row["image_1"]
        img2p  = row["image_2"]
        actual = int(row["target"])

        # ── get prediction ────────────────────────────────────────────────────
        if hasattr(model, "parameters"):               # PyTorch Siamese model
            img1_arr = np.array(load_img(img1p))
            img2_arr = np.array(load_img(img2p))
            t1 = torch.tensor(transform(image=img1_arr)["image"]).unsqueeze(0).to(device)
            t2 = torch.tensor(transform(image=img2_arr)["image"]).unsqueeze(0).to(device)
            with torch.no_grad():
                prob = model(t1, t2).item()
        else:                                          # sklearn baseline model
            f1   = features_dict[img1p]
            f2   = features_dict[img2p]
            feat = np.abs(f1 - f2).reshape(1, -1)
            prob = model.predict_proba(feat)[0][1]

        pred = int(prob >= 0.5)
        correct = pred == actual
        color   = "green" if correct else "red"

        # ── display images ────────────────────────────────────────────────────
        for col, img_path in [(0, img1p), (2, img2p)]:
            ax = fig.add_subplot(gs[row_i, col])
            ax.imshow(load_img(img_path))
            fname = os.path.basename(img_path)
            ax.set_title(fname, fontsize=9, pad=4)
            ax.axis("off")

        # ── display prediction info ───────────────────────────────────────────
        ax_mid = fig.add_subplot(gs[row_i, 1])
        ax_mid.axis("off")
        ax_mid.text(
            0.5, 0.5,
            f"Pred: {'SAME' if pred == 1 else 'DIFF'}\n"
            f"Prob: {prob:.1%}\n"
            f"Fact: {'Same' if actual == 1 else 'Diff'}\n"
            f"{'✔ Correct' if correct else '✘ Wrong'}",
            ha="center", va="center", fontsize=11,
            bbox=dict(facecolor=color, alpha=0.25, boxstyle="round,pad=0.8"),
            transform=ax_mid.transAxes,
        )

    plt.suptitle("Prediction Examples", fontsize=14, fontweight="bold", y=1.01)
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()
