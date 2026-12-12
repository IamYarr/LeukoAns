"""Нейросетевой подход: инференс на тестовой выборке + общие метрики.

Прогоняет обученную MobileNetV3 по test, пишет results/nn/metrics.json
(через общую функцию metrics.save_metrics, с таймингами) и JSON предсказаний.
Абляция по аугментациям живёт в train.py (--no-aug): признаки те же,
переобучать надо с другим флагом, здесь только метрики готовых весов.
"""
import argparse
import cv2
import json
import time
import torch
import torch.nn.functional as F
from pathlib import Path

#cборщик модели и классы/трансформации
from model import build_model
from dataset import val_transform, CLASSES
from metrics import save_metrics

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "Resources" / "models" / "mobilenetv3_blood_cells.pth"
TEST_DIR = BASE_DIR / "Resources" / "img" / "test"
RESULTS_DIR = BASE_DIR / "results"

COLORS = {
    "basophil": (203, 117, 0),      # синий
    "eosinophil": (0, 140, 255),    # оранжевый
    "erythroblast": (0, 0, 222),    # красный
    "ig": (156, 0, 201),            # фиолетовый
    "lymphocyte": (222, 191, 0),    # голубой
    "monocyte": (0, 121, 168),      # охристый
    "neutrophil": (0, 153, 68),     # зелёный
    "platelet": (160, 160, 160),    # серый
}

def _read_train_meta(model_path):
    """Параметры обучения из <weights>.meta.json рядом с файлом весов."""
    meta_path = model_path.with_suffix(".meta.json")
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def run_inference(tag="nn", render=True, model_path=None):
    model_path = Path(model_path) if model_path else MODEL_PATH
    # Проверка наличия обученной модели
    if not model_path.exists():
        print(f"Ошибка: Веса модели не найдены по пути {model_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Инференс запущен на: {device}")

    model = build_model(len(CLASSES))
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval() # Обязательно переводим в режим оценки!

    results_data = []
    predict_seconds = 0.0

    with torch.no_grad():
        for class_name in CLASSES:
            class_dir = TEST_DIR / class_name
            if not class_dir.exists():
                continue

            for img_path in class_dir.iterdir():
                if not img_path.is_file():
                    continue

                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue

                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                # Применяем валидационные трансформации (Resize + Normalize)
                transformed = val_transform(image=img_rgb)
                # Добавляем измерение батча (из [C, H, W] -> [1, C, H, W])
                tensor = transformed['image'].unsqueeze(0).to(device)

                t0 = time.time()
                # получение сырых чисел - логитов
                outputs = model(tensor)

                # логиты в проценты уверенности (от 0 до 1)
                probabilities = F.softmax(outputs, dim=1)
                confidence, predicted_idx = torch.max(probabilities, 1)
                if device.type == "cuda":
                    # GPU асинхронный: без синхронизации таймер мерил бы не то
                    torch.cuda.synchronize()
                predict_seconds += time.time() - t0

                pred_class = CLASSES[predicted_idx.item()]
                conf_value = round(confidence.item(), 4)

                results_data.append({
                    "file_name": img_path.name,
                    "true_class": class_name,
                    "predicted_class": pred_class,
                    "confidence": conf_value
                })

                if not render:
                    continue

                text = f"{pred_class}: {conf_value:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.8
                thickness = 2
                color = COLORS[pred_class]

                img_height, img_width = img_bgr.shape[:2]

                # расчет размеров текста
                (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)

                max_text_width = img_width - 20

                # текст не влезает -> пропорционально сжимаем шрифт
                if text_width > max_text_width:
                    font_scale = font_scale * (max_text_width / text_width)
                    # шрифт мелкий -> убавляем толщину линий
                    if font_scale < 0.5:
                        thickness = 1
                    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)

                cv2.rectangle(img_bgr, (10, 10), (10 + text_width, 10 + text_height + baseline), (0, 0, 0), cv2.FILLED)
                cv2.putText(img_bgr, text, (10, 10 + text_height), font, font_scale, color, thickness)
                save_path = RESULTS_DIR / "images" / f"demo_{img_path.name}"
                cv2.imwrite(str(save_path), img_bgr)

    # Общие метрики с таймингами (predictions.json пишет save_metrics)
    save_metrics(results_data, tag, None, predict_seconds,
                 extra={"approach": "MobileNetV3-Small (neural network)",
                        "device": device.type,
                        "train_seconds": train_meta.get("train_seconds")
                        if (train_meta := _read_train_meta(model_path)) is not None else None,
                        "weights": model_path.name})
    print(f"Готово! Обработано {len(results_data)} фото.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Инференс на тестовой выборке")
    parser.add_argument("--tag", default="nn",
                        help="Имя папки в results (nn / nn_no_aug для абляции)")
    parser.add_argument("--model", default=None,
                        help="Путь к весам (по умолчанию mobilenetv3_blood_cells.pth)")
    parser.add_argument("--no-render", action="store_true",
                        help="Не рисовать плашки на тестовых фото")
    args = parser.parse_args()
    run_inference(tag=args.tag, render=not args.no_render, model_path=args.model)
