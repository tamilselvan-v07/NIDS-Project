"""Optional helper to download the Kaggle NSL-KDD dataset into data/raw/."""

from pathlib import Path
import shutil
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
DATASET_SLUG = "hassan06/nslkdd"


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin is None:
        print("Kaggle CLI not found. Install it with: pip install kaggle")
        print(f"Or download manually from https://www.kaggle.com/datasets/{DATASET_SLUG}")
        print(f"and place KDDTrain+.txt and KDDTest+.txt in: {RAW_DIR}")
        return 1

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print(f"Kaggle credentials not found at: {kaggle_json}")
        print("1. Go to Kaggle -> Settings -> API -> Create New Token")
        print(f"2. Save kaggle.json to {kaggle_json}")
        print("3. Re-run: python scripts/download_data.py")
        return 1

    cmd = [
        kaggle_bin,
        "datasets",
        "download",
        "-d",
        DATASET_SLUG,
        "-p",
        str(RAW_DIR),
        "--unzip",
    ]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode == 0:
        print(f"Dataset downloaded successfully to {RAW_DIR}")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
