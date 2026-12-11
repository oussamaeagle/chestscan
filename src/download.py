"""Téléchargement d'un sous-ensemble documenté de NIH ChestX-ray14.

- Images : archives officielles NIH (Box), parties images_001 ... images_012
  (liens repris de `batch_download_zips.py` fourni par le NIH Clinical Center).
- Métadonnées (labels, listes train/test officielles, boîtes englobantes) :
  miroir Hugging Face `alkzar90/NIH-Chest-X-ray-dataset` (fichiers NIH d'origine).

Usage : python src/download.py --parts 1 2 [--keep-archives]
"""
from __future__ import annotations

import argparse
import tarfile
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

BOX_LINKS = {
    1: "https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz",
    2: "https://nihcc.box.com/shared/static/i28rlmbvmfjbl8p2n3ril0pptcmcu9d1.gz",
    3: "https://nihcc.box.com/shared/static/f1t00wrtdk94satdfb9olcolqx20z2jp.gz",
    4: "https://nihcc.box.com/shared/static/0aowwzs5lhjrceb3qp67ahp0rd1l1etg.gz",
    5: "https://nihcc.box.com/shared/static/v5e3goj22zr6h8tzualxfsqlqaygfbsn.gz",
    6: "https://nihcc.box.com/shared/static/asi7ikud9jwnkrnkj99jnpfkjdes7l6l.gz",
    7: "https://nihcc.box.com/shared/static/jn1b4mw4n6lnh74ovmcjb8y48h8xj07n.gz",
    8: "https://nihcc.box.com/shared/static/tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j.gz",
    9: "https://nihcc.box.com/shared/static/upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj.gz",
    10: "https://nihcc.box.com/shared/static/l6nilvfa9cg3s28tqv1qc1olm3gnz54p.gz",
    11: "https://nihcc.box.com/shared/static/hhq8fkdgvcari67vfhs7ppg2w6ni4jze.gz",
    12: "https://nihcc.box.com/shared/static/ioqwiy20ihqwyr8pf4c24eazhh281pbu.gz",
}
HF = "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data/"
META_FILES = {
    "Data_Entry_2017_v2020.csv": HF + "Data_Entry_2017_v2020.csv",
    "train_val_list.txt": HF + "train_val_list.txt",
    "test_list.txt": HF + "test_list.txt",
    "BBox_List_2017.csv": HF + "BBox_List_2017.csv",
}


def fetch(url: str, dest: Path, chunk: int = 1 << 20) -> Path:
    """Téléchargement en flux, avec reprise si un fichier partiel existe."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists():
        print(f"[ok] {dest.name} déjà présent")
        return dest
    done = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={done}-"} if done else {}
    with requests.get(url, stream=True, headers=headers, timeout=60) as r:
        r.raise_for_status()
        if done and r.status_code != 206:  # pas de reprise possible
            done = 0
        total = int(r.headers.get("Content-Length", 0)) + done
        mode = "ab" if done else "wb"
        with open(part, mode) as f:
            got, last = done, -1
            for block in r.iter_content(chunk):
                f.write(block)
                got += len(block)
                step = int(got // 250e6)  # un message tous les 250 Mo
                if step != last:
                    pct = f"{100 * got / total:.0f} %, " if total > done else ""
                    print(f"  {dest.name}: {pct}{got / 1e9:.2f} Go", flush=True)
                    last = step
    part.rename(dest)
    return dest


def extract(archive: Path, out_dir: Path) -> int:
    """Extrait uniquement les PNG (chemins aplatis, pas de traversée de répertoire)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar:
            name = Path(m.name).name
            if not m.isfile() or not name.endswith(".png"):
                continue
            src = tar.extractfile(m)
            (out_dir / name).write_bytes(src.read())
            n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--keep-archives", action="store_true")
    args = ap.parse_args(argv)

    for fname, url in META_FILES.items():
        fetch(url, RAW / fname)

    for p in args.parts:
        marker = RAW / f"images_{p:03d}.done"
        if marker.exists():
            print(f"[ok] images_{p:03d} déjà extrait")
            continue
        arc = fetch(BOX_LINKS[p], RAW / f"images_{p:03d}.tar.gz")
        n = extract(arc, RAW / "images")
        marker.write_text(str(n))
        print(f"[ok] images_{p:03d} : {n} images extraites")
        if not args.keep_archives:
            arc.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
