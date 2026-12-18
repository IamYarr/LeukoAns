# LeukoAns — распознавание клеток крови (Computer Vision)

Прототип локальной системы машинного зрения, которая классифицирует лейкоциты (и тромбоциты) по фотографиям. Система возвращает предсказанный класс и степень достоверности.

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
*   **`dataset.py`** — загрузка данных и аугментации через Albumentations. Единственный источник списка `CLASSES`.
*   **`model.py`** — загружает предобученные веса (transfer learning) и адаптирует классификатор под 8 классов.
*   **Нейросетевой подход:** **`train.py`** — обучает MobileNetV3-Small 30 эпох и перезаписывает веса, если эпоха оказалась лучшей; параметры обучения сохраняются рядом с весами в `<веса>.meta.json`. **`inference.py`** — предсказывает классы для тестовых фото и пишет метрики прогона (accuracy, macro-F1, precision/recall/F1 по классам, матрицу ошибок, тайминги) через общую функцию ниже.
*   **Классический подход:** **`classic.py`** — порог Оцу для поиска ядра клетки, очистка маски, простые числа (площадь ядра, цвет, число частей) и дерево решений. Извлечение признаков, обучение и оценка на тесте — за один запуск.
*   **Подход Лавса:** **`laws.py`** — текстурные энергии Лавса (пары L5/E5/S5/R5) плюс цвет, затем логистическая регрессия или линейный SVM. Тоже одна команда.
*   **`metrics.py`** — общая функция оценки: каждый прогон пишет `results/<прогон>/metrics.json`, `metrics.txt`, `predictions.json`, `confusion_matrix.png` и обновляет сводную таблицу `results/summary.txt`.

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
Всё для быстрого старта (демо-датасет + обученные веса) упаковано в `Resources/trial-data/dataset_and_weights.zip`. Распакуйте архив в `Resources/`; внутри:
- `raw_img/<класс>/` — по 40 демо-фото из test-сплита на класс (320 всего) для быстрого прогона;
- `models/mobilenetv3_blood_cells.pth` (+ `_noaug.pth`) — обученные веса нейросети;
- `models/classic_tree.joblib`, `models/laws_logreg.joblib` — обученные модели классики и Лавса (все абляционные варианты: `classic_no_cleaning_tree`, `laws_svm`, `laws_no_texture`, `laws_no_L5E5`, `laws_win9`, `laws_win25`); параметры признаков — в соседних `.meta.json`.

Все модели обучены авторами на **полном train-сплите**; ноутбук и скрипты только загружают эти артефакты и гоняют инференс на test-сплите. Демо-фото взяты из test-сплита, поэтому метрики на них честные (без утечки train-test).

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

### 2. Нейросетевой подход
```bash
# обучение (оба варианта — это и есть абляция по аугментациям):
.\venv\Scripts\python Resources\code\train.py --seed 7                 # с аугментациями -> Resources/models/mobilenetv3_blood_cells.pth
.\venv\Scripts\python Resources\code\train.py --seed 7 --no-aug        # без аугментаций -> ..._noaug.pth

# инференс + метрики + тайминги (одна команда на каждый обученный вариант):
.\venv\Scripts\python Resources\code\inference.py --no-render          # -> results/nn/
.\venv\Scripts\python Resources\code\inference.py --tag nn_no_aug --no-render --model Resources\models\mobilenetv3_blood_cells_noaug.pth
                                                                       # -> results/nn_no_aug/
```
Без `--no-render` тестовые фото сохраняются с предсказанным классом и confidence в `results/<прогон>/images/`. Без `--model` берутся веса по умолчанию.

### 3. Классический подход (Оцу + дерево решений)
Извлечение признаков, обучение и оценка на тесте — одна команда:
```bash
.\venv\Scripts\python Resources\code\classic.py --seed 7               # -> results/classic/
.\venv\Scripts\python Resources\code\classic.py --seed 7 --no-cleaning # абляция: без очистки маски -> results/classic_no_cleaning/
```

### 4. Подход Лавса (+ логрег / SVM)
Тоже одна команда; флаги — это абляции:
```bash
.\venv\Scripts\python Resources\code\laws.py --seed 7                  # текстуры + логрегрессия -> results/laws/
.\venv\Scripts\python Resources\code\laws.py --seed 7 --classifier svm # то же с линейным SVM -> results/laws_svm/
.\venv\Scripts\python Resources\code\laws.py --seed 7 --no-texture     # абляция: только цвет и яркость -> results/laws_no_texture/
.\venv\Scripts\python Resources\code\laws.py --seed 7 --drop L5E5      # абляция: минус одна пара Лавса -> results/laws_no_L5E5/
.\venv\Scripts\python Resources\code\laws.py --seed 7 --window 9       # абляция: окно энергии 9  -> results/laws_win9/
.\venv\Scripts\python Resources\code\laws.py --seed 7 --window 25      # окно 25 -> results/laws_win25/
```

Каждый прогон (любой подход, любая абляция) пишет `results/<прогон>/metrics.json` с accuracy (+ 95% ДИ Вильсона), macro-F1, precision/recall/F1 по классам, матрицей ошибок и таймингами обучения/предсказания, плюс `predictions.json` с предсказаниями по каждому фото, и добавляет строку в сводную таблицу `results/summary.txt`.

## Методика замера времени

`predict` — это время **«от готовой картинки до ответа»**: чтение файла, вся предобработка / извлечение признаков и сам вызов модели. Ничего не кэшируется и не меряется по частям — три подхода сравниваются на равных. `train` у классики и Лавса включает извлечение признаков по тренировочной выборке (в сводке показано как `<признаки>+<обучение>`).

Железо, на котором получены опубликованные числа: классика и Лавс считали на CPU (scikit-learn), нейросеть — на GPU NVIDIA RTX 4060 (поле `device` в каждом `metrics.json`). Поэтому тайминги между подходами сравнивайте с этой разницей в уме.

Нейросеть предсказывает по одному изображению (batch size 1, как в реальном локальном применении); перед остановкой таймера вызывается `torch.cuda.synchronize()`, чтобы асинхронная работа GPU не обрезалась.

## Честность гиперпараметров

Классика и Лавс используют **значения scikit-learn по умолчанию** (дерево решений, LogisticRegression, LinearSVC; только `max_iter=5000`/`random_state` для воспроизводимости). На валидационной выборке они **не настраивались** — val-сплит для них не трогается, поэтому их тестовые числа не раздуты перебором гиперпараметров. Основная конфигурация Лавса (окно 15 + логистическая регрессия) зафиксирована заранее; остальные окна и SVM приводятся как абляции, а не как отобранный лучший результат. Нейросеть val-сплит использует — для выбора весов лучшей эпохи (по val loss/accuracy).

## Результаты работы
Сохраняются в `results/` (в корне проекта, вне git):
- `<прогон>/metrics.json` — accuracy, macro-F1, precision/recall/F1 по классам, матрица ошибок, тайминги обучения/предсказания;
- `<прогон>/metrics.txt` — то же в виде читаемой таблицы;
- `<прогон>/predictions.json` — предсказания по каждому фото (все подходы);
- `<прогон>/confusion_matrix.png` — отрисованная матрица ошибок;
- `<прогон>/images/` — тестовые фото с предсказанным классом и confidence (если включена отрисовка);
- `summary.txt` — сводная таблица всех прогонов.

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
