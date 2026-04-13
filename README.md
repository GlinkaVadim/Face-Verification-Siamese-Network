# Face Verification — Siamese Network

Проект по верификации лиц на основе **Siamese Network** с backbone **EfficientNetB0**, обученной end-to-end с использованием комбинированной функции потерь (BCE + Contrastive Loss).

## Результаты

| Модель | Accuracy | AUC-ROC |
|---|---|---|
| VGG16 + SVM (baseline) | 75.0% | — |
| ResNet50 + SVM (baseline) | 75.0% | — |
| **Siamese EfficientNetB0 (этот проект)** | **84.5%** | **0.912** |

**+9.5 процентных пунктов** над лучшим baseline.

## Демонстрация работы модели

![Demo](results/demo_faces.png)

Модель уверенно разделяет классы:
- Средняя вероятность для **одинаковых** лиц: **95.3%**
- Средняя вероятность для **разных** лиц: **15.5%**

## Архитектура

```
img1 ──► EmbeddingNet ──► emb1 ──┐
                                  ├──► [emb1 | emb2 | |emb1-emb2| | emb1⊙emb2] ──► MLP ──► P(same)
img2 ──► EmbeddingNet ──► emb2 ──┘
         (shared weights)
```

### Ключевые улучшения над baseline

| Компонент | Baseline | Этот проект |
|---|---|---|
| Backbone | VGG16 / ResNet50 (frozen) | **EfficientNetB0** (fine-tuned) |
| Признаки пары | `\|f1 - f2\|` | `[f1, f2, \|f1-f2\|, f1⊙f2]` |
| Обучение | Нет (frozen) | **End-to-end fine-tuning** |
| Аугментация | Нет | **Flip, ColorJitter, Affine, Noise** |
| Loss | — | **BCE + Label Smoothing + Contrastive** |
| LR schedule | — | **Warmup + Cosine Annealing** |
| Эмбеддинги | Сырые признаки | **L2-нормализованные (256-dim)** |

## Структура проекта

```
Face-Verification-Siamese-Network/
├── Face_Verification.ipynb   # Главный ноутбук (EDA + обучение + оценка)
├── demo.py                   # Визуальная демонстрация на реальных лицах
├── config.py                 # Все гиперпараметры
├── requirements.txt
└── src/
    ├── dataset.py            # Датасет + Albumentations аугментации
    ├── model.py              # Siamese Network + EfficientNetB0
    ├── losses.py             # BCE с label smoothing + Contrastive Loss
    ├── train.py              # Цикл обучения: warmup, cosine LR, early stopping
    └── evaluate.py           # Метрики + 5 видов визуализации
```

## Быстрый старт

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 2. Настройка Kaggle API

Скачай `kaggle.json` со страницы [kaggle.com/settings](https://www.kaggle.com/settings) и помести в:
- Linux/Mac: `~/.kaggle/kaggle.json`
- Windows: `C:\Users\<username>\.kaggle\kaggle.json`

Или установи переменную окружения:
```bash
export KAGGLE_TOKEN=<your_token>
```

### 3. Обучение

Открой `Face_Verification.ipynb` и запусти ячейки по порядку, **или** запусти скрипт:

```python
import config as C
from src.dataset import build_dataloaders
from src.model   import SiameseNetwork
from src.train   import train

# Загрузка данных
train_loader, val_loader, test_loader, _ = build_dataloaders(df, data_path, ...)

# Обучение
model = SiameseNetwork(backbone=C.BACKBONE, embedding_dim=C.EMBEDDING_DIM)
history = train(model, train_loader, val_loader, device=C.DEVICE)
```

### 4. Демонстрация

```bash
python demo.py
```

## Датасет

[face-identification](https://www.kaggle.com/datasets/juice0lover/face-identification) — 6657 пар изображений лиц (50/50 баланс классов).

## Метрики на тестовой выборке

```
              precision  recall  f1-score
  Different     0.90      0.77      0.83
       Same     0.80      0.92      0.85
   accuracy                         0.84
```

- **AUC-ROC**: 0.9118
- **EER**: 0.1547
- **Оптимальный threshold**: 0.40

## Технологии

- PyTorch 2.11 + CUDA 12.8
- timm (EfficientNetB0)
- Albumentations
- scikit-learn
- GPU: NVIDIA GeForce RTX 5060
