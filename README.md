# Flower classifier: MLOps portfolio exercise

Classifies a flower photo as one of five types (daisy, dandelion, roses, sunflowers, tulips) with a MobileNetV2 transfer-learning model, built as a reproducible MLOps pipeline:
Hydra configuration, DVC data versioning, MLflow experiment tracking, Optuna hyperparameter tuning, a FastAPI web app, pytest, Docker, and GitHub Actions CI/CD with deployment to Azure.

Applied Computer Science, Data & AI 6 · MLOps portfolio exercise. Based on the course's `flower_data.py` and `flower_model.py`.

## Project structure

```
flower-mlops/
├── conf/                    # Hydra configuration (all paths and parameters)
│   ├── config.yaml
│   └── data/flowers.yaml
├── src/flower_classifier/
│   ├── data.py              # download, leak-free split, augmentation
│   └── prepare.py           # entry point for the data stages
├── tests/                   # pytest
├── dvc.yaml                 # data pipeline
├── pyproject.toml           # project metadata + tool settings
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                # makes the flower_classifier package importable
```

## Data pipeline (DVC)

```bash
dvc repro            # download -> split -> augment, only reruns what changed
dvc push             # store the data in the DVC remote
```

| Stage | What it does | Output |
|---|---|---|
| download | downloads the TensorFlow flower photos (3,670 photos, 5 classes) | `data/raw/flower_photos` |
| split | stratified split of the **original** photos: 70% train, 15% validation, 15% test | `data/split/{train,val,test}` |
| augment | writes every training photo + 3 augmented copies (flip, rotation, zoom, crop, brightness, contrast) | `data/train_augmented` |

**Why the split comes first.** The starter code augmented the whole dataset and only then split it 80/20, so augmented copies of the same photo ended up in both training and validation. That leaks information and makes the validation score too optimistic. Here only the training split is augmented, and validation and test contain untouched photos the model has never seen in any form.

All parameters are in `conf/data/flowers.yaml` and can be overridden, e.g. `python -m flower_classifier.prepare stage=augment data.augmentation.copies_per_image=2`.

## Tests

```bash
pytest
```
