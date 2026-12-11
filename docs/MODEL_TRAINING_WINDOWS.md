# DermAI model training and activation (Windows / VS Code)

This guide uses the dataset paths and column names configured for the current DermAI work. Keep the dataset outside the project; do not put the large ZIP in the source ZIP.

## 1. Configure the dataset once

In the project root, create `.env` from `.env.example` if it does not exist, then set these values (forward slashes are accepted on Windows):

```env
DATASET_ZIP=C:/Users/laxman/Downloads/datasets/imgs_part_1.zip
DATASET_METADATA=C:/Users/laxman/Downloads/datasets/metadata.csv
METADATA_IMAGE_COL=img_id
METADATA_LABEL_COL=diagnostic
METADATA_GROUP_COL=patient_id
DEVICE=cpu
```

If the dataset is stored in a different folder on your computer, change only the two file paths. Do not change the column names unless the metadata file has changed.

## 2. Prepare the image manifest

Open PowerShell in the `dermai` project root:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
cd ml
python -m dermai_ml.prepare_dataset inspect
python -m dermai_ml.prepare_dataset build --cache-size 256
python -m dermai_ml.eda
```

The known dataset version had 911 matching images across six diagnostic labels, split into train / validation / test sets. The build command prints the actual counts for the files currently on your machine. Check that it completes and writes `data/processed/manifest.csv` before training.

## 3. Run a quick pipeline test (not a final model)

```powershell
python -m dermai_ml.train --arch resnet50 --epochs 1 --max-train 200 --workers 0 --batch-size 8
```

`--max-train 200` is only a smoke test to confirm that the training pipeline works. Do not present this run as the final trained model.

## 4. Train using the full prepared training split

CPU option:

```powershell
python -m dermai_ml.train --arch resnet50 --epochs 15 --batch-size 8 --freeze-epochs 2 --patience 5 --workers 0 --device cpu
```

If the computer has a supported NVIDIA CUDA setup and the installed PyTorch build supports it, change the device and batch size:

```powershell
python -m dermai_ml.train --arch resnet50 --epochs 15 --batch-size 16 --freeze-epochs 2 --patience 5 --workers 0 --device cuda
```

Training may take a long time on CPU. Do not close the terminal until it prints `Done`. Each run creates a new folder under `ml/artifacts/` containing `model.pt`, `metadata.json`, `test_metrics.json`, prediction files and evaluation plots.

## 5. Evaluate before activating

Open the newest artifact folder and inspect `metadata.json`, `test_metrics.json`, `test_confusion_matrix.png` and `test_predictions.csv`. Pay attention to macro-F1, balanced accuracy and per-class recall, not accuracy alone. If a class has very poor recall or the metrics are unstable, do not activate that model for user-facing predictions; improve the data / training setup and evaluate again.

The previously tested one-epoch, 200-image smoke run had weak metrics (test macro-F1 about 0.12 and balanced accuracy about 0.16). It proved that the training code ran, but it is not a reliable classifier and should not be treated as a finished model.

## 6. Register and activate in DermAI

1. Start the backend and frontend from the project root in two PowerShell terminals:

   ```powershell
   .\scripts\run_backend.ps1
   ```
   ```powershell
   .\scripts\run_frontend.ps1
   ```

2. Sign in using an account assigned the `ml_engineer` or `admin` role. Public registration creates a patient account; a professional role selected during registration is stored as a request for an administrator to approve.
3. Open **Models** and choose **Scan for new artifacts**. The backend scans `ml/artifacts/*/metadata.json` and registers the newly trained run.
4. Review the displayed held-out metrics. Select **Activate** only for the model you have evaluated and are willing to use for experimental research output.
5. Upload an image through a case. The analysis report should show model status, predicted class, confidence, top predictions and available explanation images when inference completes. If it says no model is active, return to Models and check activation and PyTorch availability.

If the backend was installed without the ML dependencies, activate the virtual environment and install them from the project root:

```powershell
.\.venv\Scripts\pip install -r backend\requirements-ml.txt
```

Then restart the backend.

## Important limitation

DermAI is an academic research prototype, not a medical diagnostic device. Public skin-image datasets may not represent ordinary mobile-phone photographs. Held-out dataset metrics do not establish real-world or clinical performance. Never use a model prediction as a diagnosis or treatment decision; qualified healthcare professionals must make clinical assessments.
