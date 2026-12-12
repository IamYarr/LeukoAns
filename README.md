# LeukoAns — Blood Cell Recognition 

Prototype of a local machine vision system that classifies white blood cells (and platelets) from microscope photos. It returns the predicted class and confidence.

Uses MobileNetV3-Small by default; another model can be plugged in. Russian version: `README_RUS.md`.

## Classification (8 classes)
1. `basophil`
2. `eosinophil`
3. `erythroblast`
4. `ig` — immature granulocytes (promyelocytes, myelocytes, metamyelocytes)
5. `lymphocyte`
6. `monocyte`
7. `neutrophil`
8. `platelet`

## Project Architecture

*   **`prepare_data.py`** — splits the dataset 70/15/15 into `train`/`val`/`test` (stratified by class). Copies photos from `raw_img` under UUID names and records the split and seed in `Resources/split.json`. No class balancing during training.
*   **`dataset.py`** — data loading and augmentations via Albumentations.
*   **`model.py`** — loads pretrained weights (transfer learning) and adapts the classifier to the 8 classes.
*   **`train.py`** — trains for 30 epochs and overwrites the weights when an epoch is the best so far.
*   **`inference.py`** — predicts classes for test photos, renders them and writes `inference_results.json`.
*   **`evaluate.py`** — computes accuracy, macro-F1, per-class precision/recall/F1 and a confusion matrix from `inference_results.json` into `results/metrics/`.

## Deployment and Data Handling

Python 3.12 is required. Dependencies are in `requirements.txt`; an isolated environment is recommended:

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt   # Windows
venv/bin/pip install -r requirements.txt  #Linux
```

### PyTorch: CPU and GPU

`requirements.txt` does **not** install torch — pick the build for your hardware:

```bash
# NVIDIA GPU (as used by the authors, RTX 4060 / cu128):
venv\Scripts\pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

# CPU only (slower):
venv\Scripts\pip install torch==2.14.1 torchvision==0.29.1
```

> **Note.** If you have a different GPU (different CUDA capability) or no NVIDIA GPU at all, do not reuse the authors' CUDA build blindly: either install the torch build matching your hardware (see the [PyTorch install matrix](https://pytorch.org/get-started/locally/)), or train your own weights from scratch with any build and use the resulting `mobilenetv3_blood_cells.pth` — the model itself is hardware-independent. Check your setup with `python -c "import torch; print(torch.cuda.is_available())"`.

### 0. Dataset and weights archive
Everything needed for a quick start (dataset + trained weights) is packed in `Resources/trial-data/dataset_and_weights.zip`. Unpack it into `Resources/`; it contains:
- `raw_img/<class>/` — source photos;
- `models/mobilenetv3_blood_cells.pth` — trained weights.

[PBC dataset](https://data.mendeley.com/datasets/snkd93bnjr/1) (Acevedo et al., 2020, CC BY 4.0): 17,092 microscopic images of normal peripheral blood cells, acquired with CellaVision DM96 at Hospital Clinic de Barcelona, annotated by expert clinical pathologists. Related paper: [Acevedo et al., Comput. Methods Programs Biomed. 2020](https://doi.org/10.1016/j.cmpb.2019.105020).

Download the archive and place the eight per-class folders into `Resources/raw_img/`:

```
Resources/raw_img/basophil/    (1218 images)
Resources/raw_img/eosinophil/  (3117)
Resources/raw_img/erythroblast/(1551)
Resources/raw_img/ig/          (2895)
Resources/raw_img/lymphocyte/  (1214)
Resources/raw_img/monocyte/    (1420)
Resources/raw_img/neutrophil/  (3330)
Resources/raw_img/platelet/    (2348)
```

### 1. Dataset preparation
```bash
.\venv\Scripts\python Resources\code\prepare_data.py --seed 7
```
Copies photos from `raw_img` to `Resources/img/` (train/val/test); originals stay in place. The same seed gives the same split, saved to `Resources/split.json`.

### 2. Training
```bash
.\venv\Scripts\python Resources\code\train.py --seed 7
```
The weights of the best epoch are saved to `Resources/models/mobilenetv3_blood_cells.pth`.

### 3. Inference and metrics
```bash
.\venv\Scripts\python Resources\code\inference.py   # JSON + rendered images
.\venv\Scripts\python Resources\code\evaluate.py    # metrics and confusion matrix
```

## Results
Results live in `results/` (project root, gitignored):
- `images/` — images with the predicted class and confidence;
- `inference_results.json` — structured output for integration with external systems;
- `metrics/` — `metrics.json`, `metrics.txt`, `confusion_matrix.png`.

```json
{
    "file_name": "BA_100.jpg",
    "true_class": "basophil",
    "predicted_class": "basophil",
    "confidence": 0.9987
}
```

## License
Code — MIT (see `LICENSE`). Dataset — [CC BY 4.0](https://data.mendeley.com/datasets/snkd93bnjr/1) by Acevedo, Merino, Alférez, Molina, Boldú, Rodellar.
