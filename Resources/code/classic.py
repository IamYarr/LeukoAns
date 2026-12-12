"""Классический подход: ядро клетки по порогу Оцу + дерево решений.

Из каждой картинки достаём числа: площадь/доля ядра, цветовые статистики
внутри ядра и по картинке, число связных частей маски (до и после очистки).
На них обучаем DecisionTreeClassifier. Абляция: --no-cleaning выключает
морфологическую очистку маски (остальное то же самое, вплоть до seed).
"""
import argparse
import time

import cv2
import numpy as np
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier

from metrics import save_metrics, CLASSES

BASE_DIR = Path(__file__).resolve().parent.parent.parent
IMG_DIR = BASE_DIR / "Resources" / "img"

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def cell_features(img_rgb, clean_mask=True, min_area=30):
    """Числа одной картинки: геометрия ядра, цвет, число частей.

    Оцу по инвертированной яркости (ядра темнее фона), затем опционально
    морфологическая очистка; возвращаем вектор признаков.
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # Порог Оцу по инвертированной яркости: ядра темнее фона
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    if clean_mask:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, se)

    mask = th > 0
    n_parts = cv2.connectedComponents(mask.astype(np.uint8))[0] - 1
    area = int(mask.sum())
    area_frac = area / mask.size

    # Цвет: средние/стд каналов внутри ядра и по всей картинке
    means, stds = [], []
    for c in range(3):
        ch = img_rgb[:, :, c]
        means.append(ch[mask].mean() / 255.0 if area else 0.0)
        stds.append(ch[mask].std() / 255.0 if area else 0.0)
        means.append(ch.mean() / 255.0)
        stds.append(ch.std() / 255.0)

    feats = [area_frac, float(n_parts), min_area] + means + stds
    return np.asarray(feats, dtype=np.float32), th


def load_split(split_dir):
    """Все картинки сплита: пути + метки классов (папка = класс)."""
    paths, labels = [], []
    for label, class_name in enumerate(CLASSES):
        class_dir = split_dir / class_name
        if not class_dir.exists():
            continue
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() in IMG_EXTENSIONS:
                paths.append(img_path)
                labels.append(label)
    return paths, np.asarray(labels)


def read_rgb(path):
    img = cv2.imread(str(path))
    if img is None:  # единичные битые файлы в датасете
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def run_classic(seed=7, clean_mask=True):
    np.random.seed(seed)

    train_paths, y_train = load_split(IMG_DIR / "train")
    test_paths, y_test = load_split(IMG_DIR / "test")
    print(f"Классика: train {len(train_paths)}, test {len(test_paths)}, "
          f"очистка маски: {'вкл' if clean_mask else 'выкл'}")

    t0 = time.time()
    train_imgs = [read_rgb(p) for p in train_paths]
    train_keep = [im is not None for im in train_imgs]
    kept_train = [p for p, ok in zip(train_paths, train_keep) if ok]
    X_train = np.stack([cell_features(im, clean_mask)[0]
                        for im, ok in zip(train_imgs, train_keep) if ok])
    del train_imgs
    feature_seconds = time.time() - t0

    t0 = time.time()
    tree = DecisionTreeClassifier(random_state=seed).fit(X_train, y_train[train_keep])
    train_seconds = time.time() - t0

    # Честный predict: от готовой картинки до ответа - чтение, признаки, предсказание
    t0 = time.time()
    test_imgs = [read_rgb(p) for p in test_paths]
    test_keep = [im is not None for im in test_imgs]
    kept_test = [p for p, ok in zip(test_paths, test_keep) if ok]
    X_test = np.stack([cell_features(im, clean_mask)[0]
                       for im, ok in zip(test_imgs, test_keep) if ok])
    y_pred = tree.predict(X_test)
    predict_seconds = time.time() - t0

    records = [{"file_name": p.name, "true_class": CLASSES[int(t)],
                "predicted_class": CLASSES[int(pr)]}
               for p, t, pr in zip(kept_test, y_test[test_keep], y_pred)]
    tag = "classic" if clean_mask else "classic_no_cleaning"
    save_metrics(records, tag, train_seconds, predict_seconds,
                 extra={"approach": "classic (Otsu mask + decision tree)",
                        "mask_cleaning": clean_mask, "seed": seed,
                        "feature_seconds": round(feature_seconds, 2),
                        "device": "CPU", "hyperparams": "sklearn defaults (no val tuning)"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Классика: Оцу + дерево решений")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-cleaning", action="store_true",
                        help="Абляция: без морфологической очистки маски")
    args = parser.parse_args()
    run_classic(seed=args.seed, clean_mask=not args.no_cleaning)
