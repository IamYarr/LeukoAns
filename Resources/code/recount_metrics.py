"""Одноразовый пересчёт метрик для уже посчитанных прогонов.

Читает предсказания из results/<run>/predictions.json (или собирает их заново
из confusion-матрицы), логов таймингов там нет - поэтому тайминги здесь
не трогаем: они корректны у прогонов, сделанных после добавления metrics.py.
Пересчёт нужен только прогонам со старым форматом; для них же восстанавливаем
records из confusion_matrix (файл per-image не сохранялся).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import save_metrics  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"

# Старые прогоны: confusion_matrix -> records, тайминги переносим как были
LEGACY = {
    "classic": {"train_seconds": 68.96, "predict_seconds": 0.0001},
    "classic_no_cleaning": {"train_seconds": 66.79, "predict_seconds": 0.0001},
    "laws": {"train_seconds": 152.43, "predict_seconds": 0.0001},
    "laws_no_texture": {"train_seconds": 32.18, "predict_seconds": 0.0001},
    "laws_no_L5E5": {"train_seconds": 132.51, "predict_seconds": 0.0001},
    "laws_win9": {"train_seconds": 158.79, "predict_seconds": 0.0001},
    "laws_win25": {"train_seconds": 151.22, "predict_seconds": 0.0001},
}

for run, timing in LEGACY.items():
    mf = RESULTS_DIR / run / "metrics.json"
    if not mf.exists():
        continue
    m = json.loads(mf.read_text(encoding="utf-8"))
    cm = m["confusion_matrix"]["values"]
    names = m["confusion_matrix"]["classes"]
    records = []
    for i, row in enumerate(cm):
        for j, count in enumerate(row):
            records += [{"true_class": names[i], "predicted_class": names[j]}] * count
    save_metrics(records, run, timing["train_seconds"], timing["predict_seconds"],
                 extra={k: v for k, v in m.items()
                        if k not in ("confusion_matrix", "per_class")})
