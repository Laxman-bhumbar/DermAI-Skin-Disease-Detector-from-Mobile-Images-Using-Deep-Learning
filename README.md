# DermAI: Skin Disease Detector from Mobile Images (Deep Learning)

A screening / research / clinical **decision-support** platform (never an autonomous diagnostic system):
React web app, Expo mobile client, FastAPI backend, PostgreSQL/SQLite, PyTorch (timm) model zoo,
lesion localisation, Grad-CAM explainability, reports, dashboards, Docker and monitoring.

> **Read `CHECKLIST.md` first.** It states, requirement by requirement, what was automatically tested,
> what was written but could not be run in the authoring environment, and what is limited.
> No accuracy figure appears anywhere in this repo: every metric is computed by *your* training run on *your* dataset.

## Layout
```
backend/   FastAPI app (auth, RBAC, cases, analyses, models, dashboards, reports) + tests
ml/        dermai_ml package: dataset prep, quality, segmentation, preprocessing, training, evaluation,
           ensemble, comparison, Grad-CAM, inference, risk protocol   (+ tests, config)
frontend/  React + TypeScript + Tailwind web app (responsive, camera capture)
mobile/    Expo / React Native client (starting point, untested on a device)
scripts/   Windows PowerShell setup/run scripts, create_admin.py
deploy/    Prometheus, Grafana, Kubernetes example   |   docker-compose.yml, Dockerfiles, CI workflow
```

## Windows + VS Code: step by step

**0. Install once:** Python 3.10-3.12, Node.js 20+ (22 is fine), VS Code. (Optional: PostgreSQL, Docker Desktop, an NVIDIA GPU + CUDA build of PyTorch.)

**1. Open the project.** Unzip, then in VS Code: *File > Open Folder* > the `dermai` folder. Open a terminal (*Terminal > New Terminal*, PowerShell).

**2. Place the dataset.** Keep `dataset.zip` and `metadata.csv` where they are (e.g. `D:\datasets\`). Nothing is copied into the repo until step 4.

**3. Environment setup.**
```powershell
Set-ExecutionPolicy -Scope Process Bypass      # allows the scripts for this window only
.\scripts\setup.ps1                            # venv, Python deps, PyTorch, npm install, creates .env with a random SECRET_KEY
```
Then edit `.env` and set:
```
DATASET_ZIP=D:/datasets/dataset.zip
DATASET_METADATA=D:/datasets/metadata.csv
```
For an NVIDIA GPU, install the CUDA build of PyTorch from https://pytorch.org/get-started/locally/ instead of the default one, and set `DEVICE=cuda`.

**4. Inspect and prepare the dataset.** I never saw your files, so nothing about them is hard-coded.
```powershell
.\.venv\Scripts\Activate.ps1
cd ml
python -m dermai_ml.prepare_dataset inspect     # prints REAL columns, detects image-id/label columns, class counts, candidate group columns
```
Read the output. If the detected columns are wrong (or a patient/lesion-id column exists), set `METADATA_IMAGE_COL`, `METADATA_LABEL_COL`, `METADATA_GROUP_COL` in `.env`. A group column matters: it keeps images of the same lesion/patient in one split and prevents leakage. Then:
```powershell
python -m dermai_ml.prepare_dataset build --cache-size 256   # extract, validate, group-aware stratified split -> data\processed\manifest.csv
python -m dermai_ml.eda                                      # class distribution, sizes, split balance
```
It also writes `ml/config/risk_protocol.template.json` listing your real classes with empty risk values (see "Risk categories").

**5. Database.** Default is SQLite (`data/dermai.db`), no setup. Tables are created at start-up. For PostgreSQL: create a database and user, then set in `.env`
`DATABASE_URL=postgresql+psycopg2://USER:PASSWORD@localhost:5432/dermai`. (`docker compose up` does this for you.)

**6. Train models** (still in `ml/`, venv active). Quick wiring test first, then the real runs:
```powershell
python -m dermai_ml.train --arch resnet50 --epochs 1 --max-train 200 --workers 0   # smoke test, minutes on CPU
# All eight architectures + comparison in one go (run from the repo ROOT, not ml/):  .\scripts\train_all.ps1
python -m dermai_ml.ensemble --members <artifact1> <artifact2> <artifact3> --weighted
python -m dermai_ml.compare                                                         # ml/artifacts/comparison.csv|md|png, best_model.json
python -m dermai_ml.evaluate_quality --n 200                                        # quality-gate detection rates on synthetic degradations
```
Each run writes `ml/artifacts/<name>/` with `model.pt`, `metadata.json`, `test_metrics.json` (accuracy, precision, recall, F1, sensitivity, specificity, balanced accuracy, MCC, OvR AUC, ECE, per-class TP/TN/FP/FN, confusion matrix), plots and predictions. Class imbalance options: `--loss weighted_ce|focal`, `--sampler weighted`. Training uses transfer learning with a frozen-backbone warm-up (`--freeze-epochs`), AdamW, cosine schedule, early stopping and best-on-validation checkpoints. Optional MLflow: add `--mlflow`.
If (and only if) you have lesion masks: `python -m dermai_ml.train_segmentation --mask-dir <dir> --mask-suffix <suffix>` (U-Net, reports Dice/IoU/Hausdorff against the classical method).

**7. Start the app** (two terminals, repo root):
```powershell
.\scripts\run_backend.ps1      # http://localhost:8000  (API docs: /api/docs)
.\scripts\run_frontend.ps1     # http://localhost:5173
```

**8. Admin setup.**
```powershell
.\.venv\Scripts\python scripts\create_admin.py --email you@example.com     # prompts for a password
```
Sign in at http://localhost:5173, open **Administration** and create users for each role (clinician, researcher, ml_engineer). Public registration only creates *patient* accounts. Open **Models > Scan for new artifacts > Activate** to serve a trained model (the API needs PyTorch installed, which `setup.ps1` does).

**9. Test every major feature.**
| Feature | How |
|---|---|
| Auth / RBAC | Register a patient; sign in as admin, clinician, researcher. Researcher has no *Cases* page; patient cannot open *Administration*. 5 wrong passwords lock the account for 15 min. |
| Case management | *Cases > New case* (pseudonymous reference only), add notes as clinician, set status and a follow-up date. |
| Capture / upload | *Add image*: camera (needs `localhost`/HTTPS), phone camera app, gallery, file. Rotate and drag-crop. |
| Quality gate | Upload a blurred or very dark photo: it is rejected with reasons. Clinicians may override. |
| Segmentation | The analysis page shows lesion outline/mask; "Left/Right" selectors blend any two views with the slider. |
| Prediction | Top-N bars, calibrated confidence, uncertainty, model version, Grad-CAM / Grad-CAM++ / saliency / ViT attention. |
| Risk | Shows "not supported" until you configure a protocol (below). Low confidence gives "Requires Clinical Review". |
| History / compare | *History*: filter by date, category, model; tick two analyses of one case and compare. *Re-analyse* reruns with the active model. |
| Reports | PDF / JSON / CSV buttons on the analysis page. |
| Notifications | Bell count in the sidebar; low-quality, low-confidence, review, report and follow-up reminders. |
| Model management | *Models*: metrics table, per-class details, activate, roll back. |
| Monitoring | `http://localhost:8000/metrics` (Prometheus format); Grafana via docker compose. |
| Automated tests | `cd backend; pytest -q` and `cd ml; pytest -q tests` (needs `pip install pytest`; torch tests need PyTorch). |

## Windows model-training guide

For the configured `imgs_part_1.zip` + `metadata.csv` dataset, exact PowerShell commands, full training vs. smoke-test runs, evaluation checks, model registration and activation steps are documented in [`docs/MODEL_TRAINING_WINDOWS.md`](docs/MODEL_TRAINING_WINDOWS.md). The guide keeps the dataset outside the project and explains why a one-epoch smoke test must not be treated as a final classifier.

## Risk categories (PDF section 8)
The PDF forbids inventing clinical thresholds, so risk is **off by default**. Copy `ml/config/risk_protocol.template.json` to `ml/config/risk_protocol.json`, have a clinician/supervisor fill `class_risk` using an approved protocol (`Low Risk`, `Moderate Risk`, `High Risk`), and set `"enabled": true`. "Requires Clinical Review" is a workflow flag triggered only by confidence below `low_confidence_threshold` (project-defined) and is not a severity claim.

## Docker
```powershell
copy .env.example .env      # then set SECRET_KEY, POSTGRES_PASSWORD, GRAFANA_ADMIN_PASSWORD
$env:WITH_ML=1; docker compose up --build
```
Web `:8080`, API `:8000`, Prometheus `:9090`, Grafana `:3000`. Trained artifacts are mounted from `ml/artifacts`. Cloud: push the two images to ECR/ACR and run on ECS/App Service/AKS (`deploy/k8s/dermai.yaml` is an example); set `STORAGE_BACKEND=s3`. These were not deployed from the authoring environment.

## Honest scientific limitations (please cite them in your report)
* **Domain shift.** Most public skin datasets are dermoscopic or clinic photos. Phone photos differ (lighting, white balance, distance, sensors). Held-out test metrics do **not** estimate performance on phone images. Evaluate on real phone images before drawing conclusions.
* **No masks assumed.** Without lesion masks a supervised segmenter cannot be trained or scored. The default segmenter is unsupervised (CIELAB colour distance + Otsu, k-means fallback). Its Dice/IoU can only be reported if you have masks.
* **Not a diagnosis.** Every screen, report and notification says so. Heat-maps are not evidence of clinical correctness.
* **Confidence** is temperature-scaled on the validation split; ECE is reported. It is still model confidence, not a probability of disease.
* **Privacy.** Use public/de-identified data. Uploaded images are re-encoded to strip EXIF/GPS. Only pseudonymous case references are intended.
* The quality-gate thresholds are engineering heuristics; tune them with `evaluate_quality`.
