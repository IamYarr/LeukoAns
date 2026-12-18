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
*   **`dataset.py`** — data loading and augmentations via Albumentations. Single source of `CLASSES`.
*   **`model.py`** — loads pretrained weights (transfer learning) and adapts the classifier to the 8 classes.
*   **Neural approach:** **`train.py`** — trains MobileNetV3-Small for 30 epochs and overwrites the weights when an epoch is the best so far; training parameters are saved next to the weights as `<weights>.meta.json`. **`inference.py`** — predicts classes for test photos, writes per-run metrics (accuracy, macro-F1, per-class precision/recall/F1, confusion matrix, timings) through the shared function below.
*   **Classic approach:** **`classic.py`** — Otsu threshold to find the cell nucleus, mask cleanup, simple numbers (nucleus area, color stats, part count), then a decision tree. Runs feature extraction, training and test evaluation in one go.
*   **Laws approach:** **`laws.py`** — Laws texture energies (L5/E5/S5/R5 pairs) plus color stats, then logistic regression or a linear SVM. Also single-command.
*   **`metrics.py`** — shared evaluation function: every run writes `results/<run>/metrics.json`, `metrics.txt`, `predictions.json`, `confusion_matrix.png` and updates the `results/summary.txt` comparison table.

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
Everything needed for a quick start (dataset sample + trained weights) is packed in `Resources/trial-data/dataset_and_weights.zip`. Unpack it into `Resources/`; it contains:
- `raw_img/<class>/` — 40 sample test-split photos per class (320 total) for a quick demo run;
- `models/mobilenetv3_blood_cells.pth` (+ `_noaug.pth`) — trained neural-network weights;
- `models/classic_tree.joblib`, `models/laws_logreg.joblib` — trained classic/Laws models (all ablation variants included: `classic_no_cleaning_tree`, `laws_svm`, `laws_no_texture`, `laws_no_L5E5`, `laws_win9`, `laws_win25`); feature parameters are in the neighbouring `.meta.json` files.

All models were trained by the authors on the **full train split**; the notebook and scripts only load these artifacts and run inference on the test split. The demo photos come from the test split, so the metrics computed on them are honest (no train-test leakage).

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

### 2. Neural approach
```bash
# training (both variants — this is the augmentation ablation):
.\venv\Scripts\python Resources\code\train.py --seed 7                 # with augmentations -> Resources/models/mobilenetv3_blood_cells.pth
.\venv\Scripts\python Resources\code\train.py --seed 7 --no-aug        # without augmentations -> ..._noaug.pth

# inference + metrics + timings (one command per trained variant):
.\venv\Scripts\python Resources\code\inference.py --no-render          # -> results/nn/
.\venv\Scripts\python Resources\code\inference.py --tag nn_no_aug --no-render --model Resources\models\mobilenetv3_blood_cells_noaug.pth
                                                                       # -> results/nn_no_aug/
```
Without `--no-render` the test photos are saved with predicted class and confidence in `results/<run>/images/`. Drop `--model` to use the default weights.

### 3. Classic approach (Otsu + decision tree)
Feature extraction, training and test evaluation run in a single command:
```bash
.\venv\Scripts\python Resources\code\classic.py --seed 7               # -> results/classic/
.\venv\Scripts\python Resources\code\classic.py --seed 7 --no-cleaning # ablation: raw mask -> results/classic_no_cleaning/
```

### 4. Laws texture approach (+ logreg / SVM)
Also single-command; the flags are the ablations:
```bash
.\venv\Scripts\python Resources\code\laws.py --seed 7                  # textures + logistic regression -> results/laws/
.\venv\Scripts\python Resources\code\laws.py --seed 7 --classifier svm # same with linear SVM -> results/laws_svm/
.\venv\Scripts\python Resources\code\laws.py --seed 7 --no-texture     # ablation: color/brightness only -> results/laws_no_texture/
.\venv\Scripts\python Resources\code\laws.py --seed 7 --drop L5E5      # ablation: drop one Laws pair -> results/laws_no_L5E5/
.\venv\Scripts\python Resources\code\laws.py --seed 7 --window 9       # ablation: energy window 9  -> results/laws_win9/
.\venv\Scripts\python Resources\code\laws.py --seed 7 --window 25      # ablation: energy window 25 -> results/laws_win25/
```

Every run (any approach, any ablation) writes `results/<run>/metrics.json` with accuracy (+ 95% Wilson CI), macro-F1, per-class precision/recall/F1, a confusion matrix and train/predict timings, plus `predictions.json` with per-image predictions, and appends a row to the `results/summary.txt` comparison table.

## Timing methodology

`predict` measures **from ready image to answer**: reading the file, all preprocessing / feature extraction and the model call itself. Nothing is cached or measured separately — the three approaches are compared on equal terms. `train` for classic and Laws includes feature extraction over the training set (`<feature_seconds>+<fit_seconds>` in the summary).

Hardware the published numbers were obtained on: classic and Laws run on CPU (scikit-learn, single-threaded BLAS), the neural network on an NVIDIA RTX 4060 GPU (`device` field in each `metrics.json`). Timings are therefore comparable across approaches only with that difference in mind.

The neural network predicts one image at a time (batch size 1, as in real local use); `torch.cuda.synchronize()` is called before the timer stops so asynchronous GPU work is not cut off.

## Hyperparameters: honesty note

Classic and Laws use **scikit-learn defaults** for their classifiers (decision tree, LogisticRegression, LinearSVC; only `max_iter=5000`/`random_state` for reproducibility). They are **not tuned on the validation set** — the val split is left untouched for them, so their test numbers are not inflated by hyperparameter search. The main Laws configuration (window 15 + logistic regression) was fixed in advance; other windows and classifier are reported as ablations, not as cherry-picked results. The neural network does use the val split for early weights selection (best epoch by val loss/accuracy).

## Results
Results live in `results/` (project root, gitignored):
- `<run>/metrics.json` — accuracy, macro-F1, per-class precision/recall/F1, confusion matrix, train/predict timings;
- `<run>/metrics.txt` — the same as a readable table;
- `<run>/predictions.json` — per-image predictions (all approaches);
- `<run>/confusion_matrix.png` — rendered confusion matrix;
- `<run>/images/` — test photos with the predicted class and confidence (if rendering is on);
- `summary.txt` — comparison table of all runs.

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
