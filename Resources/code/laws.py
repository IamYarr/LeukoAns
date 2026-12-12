"""Подход Лавса: текстурные признаки фильтров Лавса + линейный классификатор.

Энергии свёрток с парами векторов Лавса (L5/E5/S5/R5) в окне win, плюс
яркостные статистики. Классификатор: LogisticRegression или SVM (линейный).
Абляции:
  --no-texture   только цвет и яркость, без текстурных признаков;
  --drop GROUP   выключить одну пару Лавса (L5E5, E5S5, ...);
  --window N     размер окна усреднения энергии (9 / 15 / 25).
Меняется одна вещь за раз, seed один и тот же.
"""
import argparse
import time

import cv2
import numpy as np
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from metrics import save_metrics, CLASSES

BASE_DIR = Path(__file__).resolve().parent.parent.parent
IMG_DIR = BASE_DIR / "Resources" / "img"

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Базовые векторы Лавса длины 5 и пары фильтров
L5 = np.array([1, 4, 6, 4, 1.])
E5 = np.array([-1, -2, 0, 2, 1.])
S5 = np.array([-1, 0, 2, 0, -1.])
R5 = np.array([1, -2, 0, 2, -1.])
LAWS = [("L5E5", L5, E5), ("E5L5", E5, L5),
        ("L5S5", L5, S5), ("S5L5", S5, L5),
        ("E5S5", E5, S5), ("R5R5", R5, R5)]


def laws_features(img_rgb, win=15, active=None, use_texture=True):
    """Вектор признаков одной картинки.

    По каждой активной паре Лавса: среднее/стд карты энергии и перцентильный
    размах в окне win. Плюс яркость (std, средние и стд каналов).
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    feats = []

    if use_texture:
        for name, a, b in LAWS:
            if active is not None and name not in active:
                continue
            k = np.outer(a, b)
            k = k - k.mean()  # нулевое среднее
            resp = cv2.filter2D(gray, -1, k)
            energy = cv2.blur(np.abs(resp), (win, win))
            feats += [energy.mean(), energy.std(),
                      np.percentile(energy, 90) - np.percentile(energy, 10)]

    # Цвет/яркость: оставляем всегда, чтобы абляция меняла только текстуры
    feats.append(gray.std())
    for c in range(3):
        ch = img_rgb[:, :, c].astype(np.float32) / 255.0
        feats += [ch.mean(), ch.std()]

    return np.asarray(feats, dtype=np.float32)


def load_split(split_dir):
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


def run_laws(seed=7, win=15, classifier="logreg", use_texture=True, drop=None):
    np.random.seed(seed)
    active = None
    if use_texture and drop:
        active = {name for name, _, _ in LAWS} - {drop}

    train_paths, y_train = load_split(IMG_DIR / "train")
    test_paths, y_test = load_split(IMG_DIR / "test")
    print(f"Лавс: train {len(train_paths)}, test {len(test_paths)}, окно {win}, "
          f"классификатор {classifier}, текстуры "
          f"{'вкл' if use_texture else 'выкл'}"
          + (f", без {drop}" if drop else ""))

    t0 = time.time()
    train_imgs = [read_rgb(p) for p in train_paths]
    train_keep = [im is not None for im in train_imgs]
    X_train = np.stack([laws_features(im, win, active, use_texture)
                        for im, ok in zip(train_imgs, train_keep) if ok])
    del train_imgs
    feature_seconds = time.time() - t0

    t0 = time.time()
    if classifier == "svm":
        model = make_pipeline(StandardScaler(), LinearSVC(random_state=seed, max_iter=5000))
    else:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=seed))
    model.fit(X_train, y_train[train_keep])
    train_seconds = time.time() - t0

    # Честный predict: от готовой картинки до ответа - чтение, признаки, предсказание
    t0 = time.time()
    test_imgs = [read_rgb(p) for p in test_paths]
    test_keep = [im is not None for im in test_imgs]
    kept_test = [p for p, ok in zip(test_paths, test_keep) if ok]
    X_test = np.stack([laws_features(im, win, active, use_texture)
                       for im, ok in zip(test_imgs, test_keep) if ok])
    y_pred = model.predict(X_test)
    predict_seconds = time.time() - t0

    records = [{"file_name": p.name, "true_class": CLASSES[int(t)],
                "predicted_class": CLASSES[int(pr)]}
               for p, t, pr in zip(kept_test, y_test[test_keep], y_pred)]

    tag = "laws"
    extra = {"approach": f"Laws textures + {classifier}", "window": win,
             "use_texture": use_texture, "dropped_pair": drop, "seed": seed,
             "feature_seconds": round(feature_seconds, 2),
             "device": "CPU", "hyperparams": "sklearn defaults (no val tuning)"}
    if not use_texture:
        tag = "laws_no_texture"
    elif drop:
        tag = f"laws_no_{drop}"
    elif win != 15:
        tag = f"laws_win{win}"
    elif classifier == "svm":
        tag = "laws_svm"
    save_metrics(records, tag, train_seconds, predict_seconds, extra=extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Лавс: текстуры Лавса + линейный классификатор")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--window", type=int, default=15, choices=[9, 15, 25],
                        help="Абляция: размер окна усреднения энергии")
    parser.add_argument("--classifier", choices=["logreg", "svm"], default="logreg")
    parser.add_argument("--no-texture", action="store_true",
                        help="Абляция: только цвет и яркость, без текстур")
    parser.add_argument("--drop", choices=[name for name, _, _ in LAWS],
                        help="Абляция: выключить одну пару Лавса")
    args = parser.parse_args()
    run_laws(seed=args.seed, win=args.window, classifier=args.classifier,
             use_texture=not args.no_texture, drop=args.drop)
