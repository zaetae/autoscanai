import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mixed_brain_tumor_dataset" / "image"

for cls in ["0", "1", "2", "3"]:
    folder = DATA / cls
    if not folder.is_dir():
        print(f"{folder} does not exist")
        continue

    files = list(folder.iterdir())
    if len(files) == 0:
        print(f"{cls}: empty")
        continue

    print(f"\nClass folder {cls}: showing first 5 file names:")
    for f in files[:5]:
        print("  ", f.name)
