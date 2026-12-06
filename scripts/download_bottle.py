"""Download the MVTec AD 'bottle' category (HuggingFace mirror) for the dashboard's sample picker.

Usage (from the repository root):  python scripts/download_bottle.py
MVTec AD has its own license: check the terms on the dataset page before use or redistribution.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anomrob.data import download_mvtec_hf  # noqa: E402

print(download_mvtec_hf("bottle", ROOT / "data" / "native"))
