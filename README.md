# Flower classifier: MLOps portfolio exercise

Classifies a flower photo as one of five types (daisy, dandelion, roses, sunflowers, tulips) with a MobileNetV2 transfer-learning model, built as a reproducible MLOps pipeline:
Hydra configuration, DVC data versioning, MLflow experiment tracking, Optuna hyperparameter tuning, a FastAPI web app, pytest, Docker, and GitHub Actions CI/CD with deployment to Azure.

Applied Computer Science, Data & AI 6 · MLOps portfolio exercise. Based on the course's `flower_data.py` and `flower_model.py`.

**Live app:** http://flower-classifier-fd.germanywestcentral.azurecontainer.io:8000 · **Image:** [`fdrakalski/flower-classifier`](https://hub.docker.com/r/fdrakalski/flower-classifier) on Docker Hub

## Results

Test set: 15% of the original photos, never augmented and never used for any choice during training or tuning.

| Metric | Test |
|---|---|
| Accuracy | **0.891** |
| Macro F1 | 0.890 |
| Macro precision / recall | 0.890 / 0.891 |
| Top-2 accuracy | 0.951 |

Hyperparameters from 30 Optuna trials on the validation set (`conf/model/tuned.yaml`). `dvc metrics show` prints these numbers; the confusion matrix, per-class F1 and training curves are in MLflow and `models/plots`.

## Changes compared to the starter code

| Starter code | Problem | Fix |
|---|---|---|
| augment everything, then split 80/20 | augmented copies of one photo end up in train and validation (data leak); no test set | split the originals first (70/15/15, stratified), augment only train |
| `cv2.imread` at prediction time | OpenCV reads BGR, the model was trained on RGB | decode uploads as RGB exactly like training; tested pixel for pixel |
| no MobileNetV2 preprocessing | the backbone expects values in [-1, 1] | `Rescaling` layer inside the saved model |
| training originals centre-cropped, other images resized | different preprocessing for train vs. validation/test/uploads | every original is resized the same way |
| fixed hyperparameters | no tuning | Optuna search on the validation set, tracked in MLflow |

## Where each requirement is covered

| Requirement | Where |
|---|---|
| Augmentation + DVC | `data.py`, `dvc.yaml` (5 stages), Azure Blob remote |
| Model + tuning | `model.py`, `tune.py` (Optuna TPE + pruning), `train.py` (test evaluation, quality gate), `evaluate.py` |
| Hydra | `conf/` — every path and parameter, overridable from the command line |
| MLflow | `train.py`, `tune.py`, `tracking.py` — local server, metrics, plots, model registry |
| Git, structure, docs | venv + `requirements*.txt`, `pyproject.toml`, docstrings (checked by ruff), this README, history of small commits |
| CI/CD | `.github/workflows/` — lint, tests (≥ 75% coverage), image build + smoke test + push, deploy with rollback, model report, Dependabot |
| FastAPI web app | `flower_web.py`, `predict.py`, `static/index.html`; deployed on Azure |

## Project structure

```
flower-mlops/
├── conf/                    # Hydra configuration (all paths and parameters)
│   ├── config.yaml          # defaults list + seed
│   ├── data/flowers.yaml    # paths, split fractions, augmentation
│   ├── features/            # frozen MobileNetV2 backbone
│   ├── model/               # head hyperparameters (head.yaml = defaults, tuned.yaml = Optuna's best)
│   ├── train/               # epochs, early stopping, quality gate, output paths
│   ├── tune/optuna.yaml     # number of trials, pruner, search space
│   ├── mlflow/local.yaml    # tracking server, experiment, registered model name
│   └── web/default.yaml     # web app: model paths, upload limit (overridable with env vars)
├── src/flower_classifier/
│   ├── data.py              # download, leak-free split, augmentation
│   ├── prepare.py           # entry point for the data stages
│   ├── model.py             # feature extractor, classification head, final model
│   ├── features.py          # DVC stage: backbone features, computed once
│   ├── tune.py              # Optuna study (each trial = nested MLflow run)
│   ├── train.py             # DVC stage: final training, test evaluation, MLflow logging
│   ├── evaluate.py          # metrics, confusion matrix, training curves
│   ├── tracking.py          # MLflow setup, git commit + data version tags
│   ├── predict.py           # loads the model, preprocesses uploads exactly like training
│   ├── flower_web.py        # FastAPI app
│   └── static/index.html    # upload page
├── tests/                   # pytest
├── .github/
│   ├── workflows/ci-cd.yml  # lint, tests + coverage, build + smoke test + push image
│   ├── workflows/model-report.yml  # parameter and metric changes on pull requests
│   └── dependabot.yml       # weekly dependency updates
├── deploy/aci.yaml          # Azure Container Instances deployment (health probes)
├── Dockerfile               # web app image (multi-stage, non-root, health check)
├── .dockerignore            # only code, web config and model go into the build
├── dvc.yaml                 # data pipeline
├── pyproject.toml           # project metadata + tool settings
├── requirements.txt         # everything (training, tooling, tests)
└── requirements-web.txt     # only what the web app needs (Docker image)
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
dvc repro            # download -> split -> augment -> features -> train, only reruns what changed
dvc push             # store data, features and model in the DVC remote (Azure Blob Storage)
dvc pull             # get them on another machine
```

The DVC remote is a private container in an Azure Storage account. The URL and account name are in `.dvc/config` (in Git); the credentials are only in the git-ignored `.dvc/config.local`:

```powershell
dvc remote modify --local azure account_key <key>      # your machine: read + write
```

GitHub Actions uses a separate SAS token that can only read and list, so CI cannot change or delete data.

| Stage | What it does | Output |
|---|---|---|
| download | downloads the TensorFlow flower photos (3,670 photos, 5 classes) | `data/raw/flower_photos` |
| split | stratified split of the **original** photos: 70% train, 15% validation, 15% test | `data/split/{train,val,test}` |
| augment | writes every training photo + 3 augmented copies (flip, rotation, zoom, crop, brightness, contrast) | `data/train_augmented` |
| features | runs every image once through the frozen MobileNetV2 backbone (1280 features per image) | `data/features/*.npz` |
| train | trains the head with `conf/model/tuned.yaml`, evaluates on the test set, logs to MLflow | `models/flower_model.keras`, `models/metrics.json`, `models/plots` |

**Why the split comes first.** The starter code augmented the whole dataset and only then split it 80/20, so augmented copies of the same photo ended up in both training and validation. That leaks information and makes the validation score too optimistic. Here only the training split is augmented, and validation and test contain untouched photos the model has never seen in any form.

All parameters are in `conf/data/flowers.yaml` and can be overridden, e.g. `python -m flower_classifier.prepare stage=augment data.augmentation.copies_per_image=2`.

## Model, tuning and experiment tracking

**Model.** MobileNetV2 pre-trained on ImageNet, frozen, with a small trainable head (dropout → dense + L2 → dropout → softmax). The saved `models/flower_model.keras` contains everything, including the preprocessing (scaling to [-1, 1]), so it takes a raw RGB image of 180×180 with values 0–255.

**Why precomputed features.** The backbone is frozen and the augmentation already happened on disk, so the backbone's output for each image never changes. The `features` stage computes it once; training the head on those features takes seconds per epoch on a CPU, which makes a real hyperparameter search feasible on a laptop. After training, backbone and head are joined into one model.

**Correct evaluation.** Hyperparameters are chosen on the validation set only. The test set is used once, at the end of `train`, and the run fails if test accuracy is below `train.min_test_accuracy` (0.80).

Start the MLflow server first (separate terminal, from the project folder):

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

Then:

```bash
dvc repro features                     # data stages + backbone features
python -m flower_classifier.tune       # Optuna: 30 trials -> conf/model/tuned.yaml
dvc repro                              # trains the final model with the tuned hyperparameters
dvc metrics show                       # test accuracy, macro F1, ...
```

**Tuning (Optuna).** TPE sampler (seeded) with a median pruner that stops trials that are clearly worse than earlier ones after a few epochs. The search space (learning rate, dense units, dropout, L2, batch size) is in `conf/tune/optuna.yaml`, e.g. `python -m flower_classifier.tune tune.n_trials=50`. Tuning is deliberately not a DVC stage: it's an exploratory step, and its result (`conf/model/tuned.yaml`) is committed to Git and is a dependency of `train`.

**What MLflow records** (http://127.0.0.1:5000, experiment `flower-classifier`):

| Run | Logged |
|---|---|
| `optuna-study` | number of trials, best value and parameters, optimisation history and parameter importance plots |
| `trial-N` (nested) | the trial's hyperparameters, validation accuracy and loss, pruned/complete |
| `train` | all parameters, per-epoch loss/accuracy curves, test accuracy, top-2 accuracy, macro precision/recall/F1, F1 per class, confusion matrix, training curves, the model (registered as `flower-classifier`) |

Every run is tagged with the Git commit and the DVC hashes of the data it used, so each result can be traced back to its exact code and data. The tracking URI can be changed with the `MLFLOW_TRACKING_URI` environment variable.

## Web app (FastAPI)

After `dvc repro` (or `dvc pull`) the model is in `models/`. Start the app from the project folder:

```bash
python -m flower_classifier.flower_web
```

Open http://127.0.0.1:8000, choose or drop a photo and click **Predict**. The interactive API documentation is at http://127.0.0.1:8000/docs.

| Endpoint | Purpose |
|---|---|
| `GET /` | upload page |
| `POST /api/v1/predict` | form field `file` (an image) → predicted label, top-3 probabilities, model version, latency |
| `GET /api/v1/model` | the model being served: version, classes, input size, test metrics |
| `GET /health` | health check for Docker and Azure |

```bash
curl -F "file=@rose.jpg;type=image/jpeg" http://127.0.0.1:8000/api/v1/predict
```

**Design choices**

- **Same preprocessing as training.** `predict.py` decodes uploads as RGB with TensorFlow and resizes them (bilinear) exactly like the validation/test photos were loaded during training; a test checks this pixel for pixel. The starter code used OpenCV, which reads BGR, so colours were swapped at prediction time.
- **Model swaps without code changes.** Model, class names, version and limits come from `conf/web/default.yaml` and can be overridden with environment variables (`MODEL_PATH`, `CLASS_NAMES_PATH`, `METRICS_PATH`, `MODEL_VERSION`, `PORT`, `MAX_UPLOAD_MB`). The input size is read from the model itself, and `create_app` accepts any predictor factory (e.g. one that loads from the MLflow registry).
- **Reliable deployments.** The model is loaded once at startup; if it is missing or does not match the class names, the app refuses to start instead of failing on the first request. `/health` is used by the container health check, and every prediction reports the model version.
- **Versioned API** (`/api/v1/...`), so a future incompatible API can live next to the current one.
- **Input validation.** Non-images → 415, unreadable images → 400, uploads above 10 MB → 413.

## Docker

The image contains only the web app, its dependencies (`requirements-web.txt`, with `tensorflow-cpu`) and the trained model from `models/`, so run `dvc repro` or `dvc pull` before building.

```powershell
docker build -t fdrakalski/flower-classifier:latest --build-arg MODEL_VERSION=$(git rev-parse --short HEAD) .
docker run --rm -p 8000:8000 fdrakalski/flower-classifier:latest
```

Open http://localhost:8000. Pushing to Docker Hub by hand (normally CI does this):

```powershell
docker login
docker push fdrakalski/flower-classifier:latest
```

- **Multi-stage build.** Dependencies are installed in a build stage; the final image only gets the finished virtual environment, the code, the web config and the model. The dependency layer is cached, so a code-only change rebuilds in seconds.
- **Self-contained and traceable.** One image = one code version + one model version. `MODEL_VERSION` (the git commit) is shown by `/health`, `/api/v1/model` and every prediction, and stored as an image label.
- **Safe defaults.** Runs as an unprivileged user, and a `HEALTHCHECK` on `/health` marks the container unhealthy when the app stops answering.
- **Configurable at run time.** Any setting from `conf/web/default.yaml` can be overridden with `-e`, e.g. `docker run -e MAX_UPLOAD_MB=5 ...`, or a different model mounted with `-v` + `-e MODEL_PATH=...`.

## CI/CD (GitHub Actions)

`.github/workflows/ci-cd.yml` runs on every push and pull request:

| Job | What it does |
|---|---|
| **lint** | `ruff check`: PEP 8, import order, naming, docstrings; problems are shown inline on the commit |
| **test** | the full pytest suite; **fails below 75% coverage**; coverage table on the run's summary page, coverage and test reports as artifacts |
| **docker** (main only, after lint + test) | `dvc pull` of the model from Azure → build the image → **smoke test** the running container (`/health`, upload page, a real prediction, correct model version) → push to Docker Hub as `latest` and `sha-<commit>` |
| **deploy** (after docker) | deploys `sha-<commit>` to Azure Container Instances, waits until the live app reports the new version and answers a prediction; **rolls back** to the previous image if it doesn't |

A broken image is never pushed: the push only happens after the container has answered a real prediction. The `sha-<commit>` tag keeps every released image, so a bad release can be rolled back by deploying the previous tag.

Extra workflows:

- **Model report** (`model-report.yml`): on pull requests that touch the config or the model, the summary page shows `dvc params diff` and `dvc metrics diff` against main, so a reviewer sees how hyperparameters and test accuracy changed before merging.
- **Dependabot** (`dependabot.yml`): weekly pull requests for outdated Python packages, the Docker base image and GitHub Actions; each one is tested by CI before it can be merged.

Repository secrets: `DOCKERHUB_TOKEN` (Docker Hub access token, read & write), `AZURE_STORAGE_SAS_TOKEN` (read/list SAS for the DVC container) and `AZURE_CREDENTIALS` (service principal limited to the `flower-mlops-rg` resource group).

## Deployment (Azure)

The app runs in **Azure Container Instances** (Germany West Central):
**http://flower-classifier-fd.germanywestcentral.azurecontainer.io:8000**

`deploy/aci.yaml` defines the container: the Docker Hub image, 1 CPU / 2 GB, a public DNS name, and two health probes on `/health`: a readiness probe (no traffic before the model is loaded) and a liveness probe (Azure restarts the container when the app stops answering).

Every push to main is deployed automatically by the **deploy** job. Deploys use the immutable `sha-<commit>` tag, never `latest`, so the running version is always known (`/health` shows it) and any earlier commit can be redeployed. Manual deploy, status and logs:

```powershell
az container create --resource-group flower-mlops-rg --file deploy/aci.yaml
az container show -g flower-mlops-rg -n flower-classifier --query "{state:instanceView.state, url:ipAddress.fqdn}" -o table
az container logs -g flower-mlops-rg -n flower-classifier
az container stop -g flower-mlops-rg -n flower-classifier     # stop paying when it is not needed
```

Azure resources (resource group `flower-mlops-rg`): storage account `flowermlopsfd` (DVC remote, container `dvc`) and container group `flower-classifier`. The Azure for Students subscription only allows a few regions; Germany West Central is the closest to Antwerp.

## Tests

```bash
pytest               # tests + coverage report
ruff check .         # PEP 8, import order, docstrings
```

The tests build a tiny synthetic dataset, so they need no download, no ImageNet weights and no MLflow server (they use a temporary sqlite store). They run the whole pipeline end to end: split, augment, features, tuning, training, model registration and the quality gate. The web tests use a tiny model with the same interface as the real one.
