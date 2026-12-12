"""Общая функция метрик для всех трёх подходов.

Считает accuracy (с 95% ДИ Вильсона), macro-F1, precision/recall/F1 по классам
и матрицу ошибок из списка записей {true_class, predicted_class}. Дополнительно
принимает время обучения и предсказания в секундах. Всё пишется в свою папку
results/<name>: metrics.json, metrics.txt, predictions.json, confusion_matrix.png.
"""
import json
import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = BASE_DIR / "results"

CLASSES = ["basophil", "eosinophil", "erythroblast", "ig",
           "lymphocyte", "monocyte", "neutrophil", "platelet"]


def compute_confusion_matrix(records):
    """Таблица 'истинный класс x предсказанный': строки - правда, столбцы - прогноз."""
    idx = {c: i for i, c in enumerate(CLASSES)}
    n = len(CLASSES)
    matrix = [[0] * n for _ in range(n)]
    for record in records:
        true_idx = idx[record["true_class"]]
        pred_idx = idx[record["predicted_class"]]
        matrix[true_idx][pred_idx] += 1
    return matrix


def compute_class_metrics(matrix):
    """Precision / recall / F1 по каждому классу из матрицы ошибок."""
    n = len(CLASSES)
    per_class = {}
    for i, class_name in enumerate(CLASSES):
        tp = matrix[i][i]
        fp = sum(matrix[j][i] for j in range(n)) - tp
        fn = sum(matrix[i]) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[class_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(matrix[i]),
        }
    return per_class


def draw_confusion_matrix(matrix, save_path):
    """Отрисовка матрицы ошибок в PNG (подписи только ASCII: cv2 не умеет кириллицу)."""
    n = len(CLASSES)
    cell, left_margin, top_margin = 90, 130, 110
    width, height = left_margin + cell * n + 30, top_margin + cell * n + 40
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "Confusion matrix", (20, 40), font, 0.9, (0, 0, 0), 2)
    cv2.putText(img, "Predicted ->", (left_margin + 80, 70), font, 0.5, (90, 90, 90), 1)
    cv2.putText(img, "Actual v", (30, top_margin + 60), font, 0.5, (90, 90, 90), 1)

    short = ["baso", "eosi", "eryth", "ig", "lymph", "mono", "neut", "pltl"]
    for j, name in enumerate(short):
        x = left_margin + j * cell
        cv2.putText(img, name, (x + 12, top_margin - 15), font, 0.45, (0, 0, 0), 1)
        cv2.line(img, (x, top_margin), (x, top_margin + cell * n), (200, 200, 200), 1)
    for i, name in enumerate(CLASSES):
        y = top_margin + i * cell
        cv2.putText(img, name, (8, y + cell // 2 + 5), font, 0.42, (0, 0, 0), 1)
        cv2.line(img, (left_margin, y), (left_margin + cell * n, y), (200, 200, 200), 1)

    for i in range(n):
        row_total = max(sum(matrix[i]), 1)
        for j in range(n):
            x, y = left_margin + j * cell, top_margin + i * cell
            count = matrix[i][j]
            if count:
                # Чем больше доля в строке, тем темнее зелёный
                shade = int(210 - 140 * count / row_total)
                cv2.rectangle(img, (x, y), (x + cell, y + cell), (shade, 255, shade), cv2.FILLED)
            text = str(count)
            (tw, th), _ = cv2.getTextSize(text, font, 0.7, 1)
            cv2.putText(img, text, (x + (cell - tw) // 2, y + (cell + th) // 2),
                        font, 0.7, (0, 0, 0), 1)

    cv2.imwrite(str(save_path), img)


def wilson_ci(correct, n, z=1.96):
    """95% доверительный интервал Вильсона для доли правильных ответов."""
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) / denom) ** 0.5
    return max(0.0, center - half), min(1.0, center + half)


def save_metrics(records, out_name, train_seconds=None, predict_seconds=None, extra=None):
    """Единая точка записи метрик: results/<out_name>/{metrics.json,metrics.txt,confusion_matrix.png}.

    records - [{true_class, predicted_class, ...}], out_name - имя папки подхода/абляции.
    train_seconds / predict_seconds - тайминги; extra - доп. поля в metrics.json.
    """
    matrix = compute_confusion_matrix(records)
    per_class = compute_class_metrics(matrix)

    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(len(CLASSES)))
    accuracy = correct / total if total else 0.0
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(CLASSES)
    ci_low, ci_high = wilson_ci(correct, total)

    metrics = {
        "n_samples": total,
        "accuracy": round(accuracy, 4),
        "accuracy_ci95": [round(ci_low, 4), round(ci_high, 4)],
        "macro_f1": round(macro_f1, 4),
        "device": (extra or {}).get("device"),
        "train_seconds": round(train_seconds, 2) if train_seconds is not None else None,
        "predict_seconds": round(predict_seconds, 4) if predict_seconds is not None else None,
        "seconds_per_image": round(predict_seconds / total, 5)
        if predict_seconds is not None and total else None,
        "per_class": per_class,
        "confusion_matrix": {
            "classes": CLASSES,
            "note": "rows = actual class, columns = predicted class",
            "values": matrix,
        },
    }
    if extra:
        metrics.update(extra)

    out_dir = RESULTS_DIR / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    # Построчные предсказания для разбора ошибок
    (out_dir / "predictions.json").write_text(
        json.dumps(records, indent=4, ensure_ascii=False), encoding="utf-8")
    draw_confusion_matrix(matrix, out_dir / "confusion_matrix.png")

    timing = ""
    if train_seconds is not None:
        timing += f"   train: {train_seconds:.1f}s"
    if predict_seconds is not None:
        timing += f"   predict: {predict_seconds:.2f}s ({predict_seconds / total * 1000:.2f} ms/img)"
    lines = [
        f"Samples: {total}   Accuracy: {accuracy:.4f}   macro-F1: {macro_f1:.4f}{timing}",
        f"Accuracy 95% CI (Wilson): [{ci_low:.4f}, {ci_high:.4f}]",
        "",
        f"{'class':<13}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>9}",
    ]
    for class_name in CLASSES:
        m = per_class[class_name]
        lines.append(f"{class_name:<13}{m['precision']:>10.4f}{m['recall']:>10.4f}"
                     f"{m['f1']:>10.4f}{m['support']:>9}")
    lines += ["", "Confusion matrix (rows = actual, columns = predicted):"]
    header = " ".join(f"{c:>12}" for c in CLASSES)
    lines.append(" " * 14 + header)
    for class_name, row in zip(CLASSES, matrix):
        lines.append(f"{class_name:<14}" + " ".join(f"{v:>12}" for v in row))
    (out_dir / "metrics.txt").write_text("\n".join(lines), encoding="utf-8")

    # Сводная таблица по всем прогонам: подход/абляция, качество, тайминги
    write_summary()

    print("\n".join(lines))
    print(f"\nМетрики сохранены: {out_dir}")
    return metrics


def write_summary():
    """results/summary.txt — одна строка на каждую папку с metrics.json."""
    rows = []
    for d in sorted(RESULTS_DIR.iterdir()):
        mf = d / "metrics.json"
        if not d.is_dir() or not mf.exists():
            continue
        m = json.loads(mf.read_text(encoding="utf-8"))
        train = m.get("train_seconds")
        feats = m.get("feature_seconds")
        pred = m.get("predict_seconds")
        train_str = "n/a" if train is None else (
            f"{feats:.1f}+{train:.1f}s" if feats else f"{train:.1f}s")
        pred_str = "n/a" if pred is None else f"{pred:.2f}s"
        rows.append((d.name, m.get("accuracy"), m.get("macro_f1"), train_str, pred_str))

    header = (f"{'run':<22}{'accuracy':>9}{'macro-F1':>10}"
              f"{'train (feats+fit)':>20}{'predict':>12}")
    lines = [header, "-" * len(header)]
    lines += [f"{n:<22}{a if a is not None else '-':>9}{f if f is not None else '-':>10}"
              f"{t:>20}{p:>12}" for n, a, f, t, p in rows]
    lines += ["", "predict = от готовой картинки до ответа (признаки/предобработка включены);",
              "классика и Лавс считали на CPU, нейронка - на GPU (см. device в metrics.json)."]
    (RESULTS_DIR / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
