import sys
from pathlib import Path

# Make the shared ML package (ml/dermai_ml) importable both locally and in Docker (/app/ml).
for _p in (Path(__file__).resolve().parents[2] / "ml", Path("/app/ml")):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
