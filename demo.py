"""
Face Verification — Visual Demo
Показывает работу обученной Siamese Network на реальных парах лиц.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

import config as C
from src.model   import SiameseNetwork
from src.dataset import get_transforms

# ── 1. Конфигурация ──────────────────────────────────────────────────────────
DATASET_ROOT = r"C:\Users\V\.cache\kagglehub\datasets\juice0lover\face-identification\versions\5"
DATA_PATH    = os.path.join(DATASET_ROOT, "faces")
CSV_PATH     = os.path.join(DATASET_ROOT, "face_identification.csv")
MODEL_PATH   = str(C.MODELS_DIR / "best_siamese.pt")
SAVE_PATH    = str(C.RESULTS_DIR / "demo_faces.png")

N_SAME = 8   # пар одного человека
N_DIFF = 8   # пар разных людей
SEED   = 123

# ── 2. Загрузка модели ───────────────────────────────────────────────────────
print("Loading model...")
model = SiameseNetwork(
    backbone      = C.BACKBONE,
    embedding_dim = C.EMBEDDING_DIM,
    pretrained    = False,
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=C.DEVICE))
model.to(C.DEVICE)
model.eval()
print(f"Model loaded from {MODEL_PATH} | device: {C.DEVICE}")

# ── 3. Загрузка данных ───────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
transform = get_transforms("val", C.IMG_SIZE)

np.random.seed(SEED)
same_pairs = df[df["target"] == 1].sample(N_SAME, random_state=SEED)
diff_pairs = df[df["target"] == 0].sample(N_DIFF, random_state=SEED)
pairs = pd.concat([same_pairs, diff_pairs]).reset_index(drop=True)


def resolve(rel_path):
    p = rel_path[len("faces/"):] if rel_path.startswith("faces/") else rel_path
    return os.path.join(DATA_PATH, p)


def load_tensor(rel_path):
    img = np.array(Image.open(resolve(rel_path)).convert("RGB"))
    t   = transform(image=img)["image"]
    return t.unsqueeze(0).to(C.DEVICE)


def predict(row):
    with torch.no_grad():
        t1   = load_tensor(row["image_1"])
        t2   = load_tensor(row["image_2"])
        prob = model(t1, t2).item()
        sim  = model.cosine_sim(t1, t2).item()
    return prob, sim


# ── 4. Предсказания ──────────────────────────────────────────────────────────
print("Running inference on face pairs...")
results = []
for _, row in pairs.iterrows():
    prob, sim = predict(row)
    pred    = int(prob >= 0.5)
    actual  = int(row["target"])
    correct = pred == actual
    results.append({
        "img1_path": resolve(row["image_1"]),
        "img2_path": resolve(row["image_2"]),
        "name1":     os.path.basename(resolve(row["image_1"])),
        "name2":     os.path.basename(resolve(row["image_2"])),
        "person1":   row["image_1"].split("/")[1] if "/" in row["image_1"] else "?",
        "person2":   row["image_2"].split("/")[1] if "/" in row["image_2"] else "?",
        "prob":      prob,
        "sim":       sim,
        "pred":      pred,
        "actual":    actual,
        "correct":   correct,
    })

# ── 5. Визуализация ───────────────────────────────────────────────────────────
print("Rendering demo visualization...")

N_ROWS  = len(results)
fig_h   = 3.2 * N_ROWS
fig, axes = plt.subplots(N_ROWS, 3, figsize=(14, fig_h),
                          gridspec_kw={"width_ratios": [1, 0.55, 1]})

fig.patch.set_facecolor("#1a1a2e")

COLORS = {
    "correct_same":  "#2ecc71",   # зелёный  — правильно, одинаковые
    "correct_diff":  "#3498db",   # синий    — правильно, разные
    "wrong_same":    "#e74c3c",   # красный  — ошибка, предсказал "одинаковые"
    "wrong_diff":    "#e67e22",   # оранжевый — ошибка, предсказал "разные"
}

def get_color(r):
    if r["correct"]:
        return COLORS["correct_same"] if r["actual"] == 1 else COLORS["correct_diff"]
    else:
        return COLORS["wrong_same"] if r["pred"] == 1 else COLORS["wrong_diff"]


for i, r in enumerate(results):
    ax_l, ax_m, ax_r = axes[i]

    # ── левое фото ─────────────────────────────────────────────────────────
    img1 = Image.open(r["img1_path"]).convert("RGB")
    ax_l.imshow(img1)
    ax_l.set_title(r["person1"], fontsize=9, color="#ecf0f1", pad=4,
                   fontweight="bold")
    ax_l.axis("off")

    # ── правое фото ────────────────────────────────────────────────────────
    img2 = Image.open(r["img2_path"]).convert("RGB")
    ax_r.imshow(img2)
    ax_r.set_title(r["person2"], fontsize=9, color="#ecf0f1", pad=4,
                   fontweight="bold")
    ax_r.axis("off")

    # ── центральная панель ─────────────────────────────────────────────────
    ax_m.set_facecolor("#16213e")
    ax_m.set_xlim(0, 1)
    ax_m.set_ylim(0, 1)
    ax_m.axis("off")

    color = get_color(r)
    verdict = "SAME" if r["pred"] == 1 else "DIFF"
    truth   = "Same" if r["actual"] == 1 else "Different"
    icon    = "✔" if r["correct"] else "✘"

    # вероятность — большой текст
    ax_m.text(0.5, 0.82, f"{r['prob']:.1%}",
              ha="center", va="center", fontsize=20, fontweight="bold",
              color=color, transform=ax_m.transAxes)

    # вердикт
    ax_m.text(0.5, 0.62, verdict,
              ha="center", va="center", fontsize=14, fontweight="bold",
              color=color, transform=ax_m.transAxes)

    # косинусное сходство
    ax_m.text(0.5, 0.44, f"cos sim: {r['sim']:.3f}",
              ha="center", va="center", fontsize=9,
              color="#bdc3c7", transform=ax_m.transAxes)

    # факт
    ax_m.text(0.5, 0.28, f"Fact: {truth}",
              ha="center", va="center", fontsize=9,
              color="#95a5a6", transform=ax_m.transAxes)

    # иконка правильно/неправильно
    ax_m.text(0.5, 0.12, icon,
              ha="center", va="center", fontsize=18,
              color=color, transform=ax_m.transAxes)

    # цветная рамка вокруг центральной панели
    for spine in ax_m.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(2)
        spine.set_visible(True)

    # рамки вокруг фото
    for ax_img in [ax_l, ax_r]:
        for spine in ax_img.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)
            spine.set_visible(True)

# ── Заголовок и легенда ────────────────────────────────────────────────────
correct_count = sum(r["correct"] for r in results)
fig.suptitle(
    f"Face Verification Demo — Siamese Network (EfficientNetB0)\n"
    f"Accuracy on this sample: {correct_count}/{len(results)} = "
    f"{correct_count/len(results)*100:.0f}%   |   "
    f"Test accuracy: 84.46%   |   AUC: 0.9118",
    fontsize=13, fontweight="bold", color="white", y=1.002
)

legend_patches = [
    mpatches.Patch(color=COLORS["correct_same"], label="Correct — Same person"),
    mpatches.Patch(color=COLORS["correct_diff"], label="Correct — Different"),
    mpatches.Patch(color=COLORS["wrong_same"],   label="Wrong — Predicted Same"),
    mpatches.Patch(color=COLORS["wrong_diff"],   label="Wrong — Predicted Different"),
]
fig.legend(handles=legend_patches, loc="lower center", ncol=4,
           facecolor="#16213e", edgecolor="white",
           labelcolor="white", fontsize=9, bbox_to_anchor=(0.5, -0.01))

plt.tight_layout(pad=1.5)
plt.savefig(SAVE_PATH, dpi=130, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.show()

print(f"\nDemo saved to: {SAVE_PATH}")
print(f"\nSample results:")
print(f"  Correct: {correct_count}/{len(results)}")
print(f"  Same-person pairs: {N_SAME}  |  Different-person pairs: {N_DIFF}")
avg_prob_same = np.mean([r['prob'] for r in results if r['actual']==1])
avg_prob_diff = np.mean([r['prob'] for r in results if r['actual']==0])
print(f"  Avg probability (same person pairs):  {avg_prob_same:.3f}")
print(f"  Avg probability (different pairs):    {avg_prob_diff:.3f}")
