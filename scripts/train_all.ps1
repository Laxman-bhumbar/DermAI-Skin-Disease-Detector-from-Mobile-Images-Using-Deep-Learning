# Train the PDF's model families sequentially, then build the comparison table. Adjust --epochs/--batch-size to your hardware.
# Uses --cache-size resized images if you built the manifest with --cache-size.
$ErrorActionPreference = "Stop"
Set-Location ml
$archs = @("resnet50","densenet121","efficientnet_b0","mobilenetv3","convnext_tiny","vit_small","swin_tiny","deit_small")
foreach ($a in $archs) {
  ..\.venv\Scripts\python -m dermai_ml.train --arch $a --epochs 15 --freeze-epochs 2 --loss weighted_ce --workers 2
}
..\.venv\Scripts\python -m dermai_ml.compare
Write-Host "Next: python -m dermai_ml.ensemble --members <best three artifact names> --weighted   then re-run compare."
