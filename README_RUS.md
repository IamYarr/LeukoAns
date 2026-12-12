# LeukoAns — распознавание клеток крови (Computer Vision)

Prototype of a local machine vision system that classifies white blood cells (and platelets) from microscope photos. It returns the predicted class and confidence.

По умолчанию используется MobileNetV3-Small, при необходимости можно подключить другую модель. Английская версия: `README.md`.

## Классификация (8 классов)
1. `basophil` — базофил
2. `eosinophil` — эозинофил
3. `erythroblast` — эритробласт
4. `ig` — незрелые гранулоциты (промиелоциты, миелоциты, метамиелоциты)
5. `lymphocyte` — лимфоцит
6. `monocyte` — моноцит
7. `neutrophil` — нейтрофил
8. `platelet` — тромбоцит

## Архитектура проекта

*   **`prepare_data.py`** — разбивает датасет 70/15/15 на `train`/`val`/`test` (стратифицированно по классам). Копирует фото из `raw_img` под UUID-именами и фиксирует сплит и seed в `Resources/split.json`. Балансировка классов при обучении не выполняется.
*   **`dataset.py`** — загрузка данных и аугментации через Albumentations.
*   **`model.py`** — загружает предобученные веса (transfer learning) и адаптирует классификатор под 8 классов.
*   **`train.py`** — обучает 30 эпох и перезаписывает веса, если эпоха оказалась лучшей.
*   **`inference.py`** — предсказывает классы для тестовых фото, отрисовывает их и записывает `inference_results.json`.
*   **`evaluate.py`** — считает по `inference_results.json` accuracy, macro-F1, precision/recall/F1 по каждому классу и матрицу ошибок в `results/metrics/`.

## Развёртывание и работа с данными

Требуется Python 3.12. Зависимости — в `requirements.txt`; рекомендуется изолированное окружение:

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt   # Windows
venv/bin/pip install -r requirements.txt  #Linux
```

### PyTorch: CPU или GPU

`requirements.txt` **не** ставит torch — выберите сборку под ваше железо:

```bash
# NVIDIA GPU (как у авторов, RTX 4060 / cu128):
venv\Scripts\pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

# только CPU (медленно):
venv\Scripts\pip install torch==2.14.1 torchvision==0.29.1
```

> **Примечание.** Если у вас другая видеокарта (другая CUDA-совместимость) или нет NVIDIA вообще — не берите вслепую CUDA-сборку авторов: либо поставьте сборку torch под своё железо (см. [матрицу установки PyTorch](https://pytorch.org/get-started/locally/)), либо обучите свои веса с нуля на любой сборке и используйте полученный `mobilenetv3_blood_cells.pth` — сама модель от железа не зависит. Проверка: `python -c "import torch; print(torch.cuda.is_available())"`.

### 0. Архив датасета и весов
Всё для быстрого старта (датасет + обученные веса) упаковано в `Resources/trial-data/dataset_and_weights.zip`. Распакуйте архив в `Resources/`; внутри:
- `raw_img/<класс>/` — исходные фото;
- `models/mobilenetv3_blood_cells.pth` — обученные веса.

[Датасет PBC](https://data.mendeley.com/datasets/snkd93bnjr/1) (Acevedo и соавт., 2020, лицензия CC BY 4.0): 17 092 микроскопических изображения нормальных клеток периферической крови, полученных на анализаторе CellaVision DM96 в Hospital Clinic de Barcelona, размечены врачами-патологами. Статья по датасету: [Acevedo et al., Comput. Methods Programs Biomed. 2020](https://doi.org/10.1016/j.cmpb.2019.105020).

Скачайте архив и положите восемь папок с классами в `Resources/raw_img/`:

```
Resources/raw_img/basophil/    (1218 изображений)
Resources/raw_img/eosinophil/  (3117)
Resources/raw_img/erythroblast/(1551)
Resources/raw_img/ig/          (2895)
Resources/raw_img/lymphocyte/  (1214)
Resources/raw_img/monocyte/    (1420)
Resources/raw_img/neutrophil/  (3330)
Resources/raw_img/platelet/    (2348)
```

### 1. Подготовка данных
```bash
.\venv\Scripts\python Resources\code\prepare_data.py --seed 7
```
Копирует фото из `raw_img` в `Resources/img/` (train/val/test); оригиналы остаются на месте. Один и тот же seed даёт одинаковый сплит — он сохраняется в `Resources/split.json`.

### 2. Обучение
```bash
.\venv\Scripts\python Resources\code\train.py --seed 7
```
Веса лучшей эпохи сохраняются в `Resources/models/mobilenetv3_blood_cells.pth`.

### 3. Инференс и метрики
```bash
.\venv\Scripts\python Resources\code\inference.py   # JSON + размеченные изображения
.\venv\Scripts\python Resources\code\evaluate.py    # метрики и матрица ошибок
```

## Результаты работы
Сохраняются в `results/` (в корне проекта, вне git):
- `images/` — изображения с предсказанным классом и confidence;
- `inference_results.json` — структурированный результат для интеграции с внешними системами;
- `metrics/` — `metrics.json`, `metrics.txt`, `confusion_matrix.png`.

```json
{
    "file_name": "BA_100.jpg",
    "true_class": "basophil",
    "predicted_class": "basophil",
    "confidence": 0.9987
}
```

## Лицензии
Код — MIT (`LICENSE`). Датасет — [CC BY 4.0](https://data.mendeley.com/datasets/snkd93bnjr/1), авторы Acevedo, Merino, Alférez, Molina, Boldú, Rodellar.
