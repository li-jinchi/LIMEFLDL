"""Check that the datasets are laid out exactly as the scripts expect.

    cd code
    python verify_data.py

Exits with status 0 only if the JAFFE images, the Emotion6 images and the
Emotion6 label matrix are all in place with the expected shapes.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
JAFFE_DIR = HERE / "GLIME/jaffed_test/jaffedbase"
E6_DIR = HERE / "GLIME/emotion_6/combined_images"
E6_MAT = HERE / "GLIME/emotion_6/emotion6.mat"
JAFFE_XLSX = HERE / "GLIME/jaffed_test/newread.xlsx"

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
ok = True


def count_images(d):
    if not d.is_dir():
        return None
    return sum(1 for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def report(label, got, expected):
    global ok
    good = got == expected
    ok = ok and good
    print(f"[{'OK ' if good else 'BAD'}] {label}: {got} (expected {expected})")


report("JAFFE images  ", count_images(JAFFE_DIR), 213)
report("Emotion6 images", count_images(E6_DIR), 1980)

if E6_MAT.is_file():
    try:
        import scipy.io as sio
        labels = sio.loadmat(str(E6_MAT))["labels"]
        rows_ok = labels.shape[0] == 1980
        sums_ok = np.allclose(labels.sum(axis=1), 1.0, atol=1e-5)
        ok = ok and rows_ok and sums_ok
        print(f"[{'OK ' if rows_ok else 'BAD'}] emotion6.mat labels: {labels.shape} (expected 1980 rows)")
        print(f"[{'OK ' if sums_ok else 'BAD'}] emotion6.mat rows sum to 1")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"[BAD] emotion6.mat could not be read: {exc}")
else:
    ok = False
    print("[BAD] emotion6.mat missing")

if JAFFE_XLSX.is_file():
    try:
        import pandas as pd
        df = pd.read_excel(str(JAFFE_XLSX))
        print(f"[OK ] newread.xlsx: {df.shape}, columns {list(df.columns)[:8]}")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"[BAD] newread.xlsx could not be read: {exc}")
else:
    ok = False
    print("[BAD] newread.xlsx missing")

print("\nAll checks passed." if ok else "\nSome checks failed - see [BAD] lines above.")
sys.exit(0 if ok else 1)
