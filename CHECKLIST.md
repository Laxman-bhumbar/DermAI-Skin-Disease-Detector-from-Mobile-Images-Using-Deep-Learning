# Milestone completion checklist (honest status)

**Legend**
- **TESTED**: exercised by an automated test that was run and passed in the authoring environment (backend 26 tests, ML-core 9 tests, frontend type-check + production build).
- **WRITTEN, NOT RUN**: code exists and was syntax-checked, but could not be executed there. You must run it (see "Needs you").
- **NEEDS YOUR DATA**: cannot be completed without your real `dataset.zip`/`metadata.csv`, which were not available to me.
- **LIMITED / NOT DONE**: deliberately reduced or missing; reason given.

## Why some things are not "tested"
1. **PyTorch could not be installed** in the authoring sandbox (disk limit), so training, Grad-CAM and real inference code has never been executed. The API integration around it was tested with a fake predictor. `ml/tests/test_torch_pipeline.py` is written to verify all of it on your machine, including Grad-CAM for all 9 architectures and a train→evaluate→predict round-trip on a tiny synthetic set. **Run it first** (`cd ml; pytest -q tests`). Expect to fix small issues; I cannot claim it passes.
2. **Your dataset was not available**, so no column, class name or accuracy is known. Dataset tooling was tested on a synthetic zip/CSV I generated (clearly a pipeline test, not data).
3. **Docker, browsers, phones and cloud accounts were not available.** Docker images, compose, Kubernetes manifest, the mobile app and the UI in a real browser were not run.

## Milestone 1 (Weeks 1-2): setup, dataset, core
| Requirement | Status |
|---|---|
| Project objectives/workflow, architecture, DB schema (`backend/app/models.py`) | Done (TESTED via API tests) |
| Select target conditions / dataset, understand structure, EDA, class distribution | `prepare_dataset inspect/build` + `eda`: pipeline TESTED on synthetic data; **NEEDS YOUR DATA** for real classes and EDA |
| UI wireframes | LIMITED: no separate wireframe documents; the React app is the design |
| Frontend + backend initialised | TESTED (backend suite; frontend builds) |
| Authentication: register, login, JWT, OAuth2 (password flow), RBAC, profile, secure passwords (bcrypt, policy), sessions (rotating refresh tokens, revocation, list/revoke), audit log, lockout | TESTED |
| OAuth2 with an external provider (Google) | WRITTEN, NOT RUN (needs your Google client credentials) |
| Five roles (patient, clinician, researcher, ML engineer, admin) | TESTED |
| Case management: create, patient/case info, notes, previous analyses, compare, history | TESTED |
| Image upload, mobile camera capture, gallery, preview, crop, rotate, orientation fix | Upload/validation/EXIF orientation TESTED. Camera/crop/rotate UI: builds, **not run in a browser** |
| Image validation (format, resolution, size, blur, dark/overexposed, completeness) | TESTED |
| Basic preprocessing pipeline | TESTED |

## Milestone 2 (Weeks 3-4): processing, lesion detection, classification
| Requirement | Status |
|---|---|
| Image quality assessment (blur, brightness, contrast, resolution, focus, lesion visibility, background, glare/occlusion; Good/Acceptable/Poor; reject/recapture) | TESTED on synthetic images. Thresholds are uncalibrated heuristics: tune with `evaluate_quality` (**NEEDS YOUR DATA**) |
| Preprocessing: resize, normalise, noise reduction, CLAHE, colour constancy, sharpening, hair removal, ROI crop, augmentation | TESTED (all but augmentation, which is WRITTEN, NOT RUN) |
| Lesion detection/segmentation: skin/lesion localisation, boundary, mask, multiple lesions, ROI extraction | Classical method TESTED (Dice > 0.9 on a synthetic ellipse only; real-image quality unknown) |
| U-Net training; Dice/IoU/pixel acc./sens./spec./Hausdorff | Metric functions TESTED. U-Net training WRITTEN, NOT RUN and **requires masks** |
| U-Net++, Attention U-Net, DeepLabV3+, Mask R-CNN, YOLO, segmentation transformers | **NOT DONE**: only classical + U-Net are provided; the others add no value without masks |
| Baseline classifier, transfer learning, multiple CNNs, class imbalance (weighted CE, focal, weighted sampler), augmentation | WRITTEN, NOT RUN |
| Prediction results, model comparison, classification reports (all PDF metrics, per-class TP/TN/FP/FN, confusion matrices) | Metrics/compare code TESTED; training-produced reports WRITTEN, NOT RUN |
| Best baseline model selection | `compare.py` selects by test macro-F1: TESTED logic, **NEEDS YOUR DATA** for results |

## Milestone 3 (Weeks 5-6): advanced AI, explainability, risk
| Requirement | Status |
|---|---|
| ResNet, DenseNet, EfficientNet, MobileNet, ConvNeXt, ViT, Swin, DeiT | WRITTEN, NOT RUN (timm; pretrained weights download on first use) |
| Ensemble (soft voting, optional validation-weighted) | WRITTEN, NOT RUN. Register only if it beats the best single model on test |
| Hyper-parameter optimisation | LIMITED: CLI flags and manual sweeps; no automated search |
| Attention mechanisms, feature fusion, multi-scale features | LIMITED: provided by the chosen architectures; no custom fusion module |
| Confidence estimation | Temperature scaling on validation, entropy, top-1/top-2 margin, ECE: logic TESTED, pipeline WRITTEN, NOT RUN |
| Grad-CAM, Grad-CAM++, saliency, ViT attention rollout, segmentation overlay, Top-N | Overlay + Top-N TESTED through the API. Grad-CAM family WRITTEN, NOT RUN. Own implementation, **Captum not used** |
| Explainability metric: lesion-region overlap | WRITTEN, NOT RUN. "Explanation stability" is **NOT implemented** |
| Risk analysis only where supported | TESTED: off by default; mapping only from a protocol file you supply; never invents thresholds |
| Analysis dashboards and prediction history | TESTED at API level; UI builds, **not viewed in a browser** |

## Milestone 4 (Weeks 7-8): reporting, testing, deployment
| Requirement | Status |
|---|---|
| Dashboards: user, clinician, researcher (de-identified), ML, admin (users, analyses, model usage, activity, stats, platform health) | TESTED (API) |
| Reports PDF / JSON / CSV with non-diagnostic disclaimer | TESTED |
| Notifications and alert levels (informational→critical), follow-up reminders, optional email | In-app TESTED. SMTP email WRITTEN, NOT RUN |
| Model management: register, version, compare, activate, rollback, dataset-version tracking | TESTED |
| End-to-end, API, image-quality and model-inference testing | API/E2E workflow TESTED with a fake predictor; real inference WRITTEN, NOT RUN |
| Security testing | LIMITED: automated authz, lockout, token revocation, upload validation, EXIF stripping, security headers. **No penetration test** |
| Performance / concurrency / GPU-utilisation testing | **NOT DONE**. Prometheus metrics for latency exist; no load test was run |
| Docker (backend, frontend, compose with PostgreSQL, Prometheus, Grafana, optional MinIO) | WRITTEN, NOT RUN (no Docker in the sandbox) |
| Cloud deployment (AWS/Azure), Kubernetes | **NOT DONE**: example manifest and S3 storage backend only; S3 path untested |
| Monitoring & logging | `/metrics` TESTED; Prometheus/Grafana config WRITTEN, NOT RUN |
| GitHub Actions CI | WRITTEN, NOT RUN |
| Documentation, user guide | README (Windows/VS Code steps), this checklist, risk protocol doc. Final presentation: **not produced** |

## Architecture items in the PDF that are simplified
* Microservices → one modular FastAPI service (the services are separate modules). Message queue/async workers: analyses run synchronously in the request.
* Redis cache, API gateway/load balancer: not implemented (nginx reverse proxy only).
* Database migrations (Alembic) not set up: tables are created at start-up; add Alembic before production schema changes.
* MongoDB, TensorFlow, MONAI: not used.
* Mobile app: Expo client (`mobile/`) is a minimal starting point, **not run on a device**.

## Needs you (in this order)
1. `cd ml; pytest -q tests` (after `setup.ps1`) and fix anything in the torch tests.
2. Run `prepare_dataset inspect`; confirm detected columns/labels; `build`.
3. Smoke-train 1 epoch, then full training, `compare`, optional `ensemble`.
4. Evaluate on real phone photos before claiming anything about mobile use.
5. Have a clinician define the risk protocol if you want risk categories.
