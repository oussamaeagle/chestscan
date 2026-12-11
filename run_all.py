"""Pipeline complet : téléchargement -> cache -> entraînement -> évaluation -> Grad-CAM."""
import argparse
import subprocess
import sys

STEPS = [
    ("download", ["src/download.py", "--parts", "1", "2"]),
    ("train", ["-m", "src.train"]),
    ("evaluate", ["-m", "src.evaluate"]),
    ("explain", ["-m", "src.explain"]),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=[], help="étapes à sauter, ex. --skip download")
    args = ap.parse_args()
    for name, cmd in STEPS:
        if name in args.skip:
            continue
        print(f"=== {name} ===", flush=True)
        subprocess.run([sys.executable, *cmd], check=True)
