"""Build the Kaggle upload ZIP for the OCR evaluation (45 test invoices + test.jsonl + code).

READ-ONLY on the project data: it copies bytes into a NEW zip under data/ocr_eval_kaggle/
(git-ignored). The originals in data/annotations/ and data/raw/ are never opened for writing.

Run:  .venv\\Scripts\\python kaggle\\ocr_eval\\stage_kaggle_zip.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ocr_evaluation import load_ground_truth  # noqa: E402

ROOT = HERE.parents[1]
TEST_JSONL = ROOT / "data" / "annotations" / "test.jsonl"
IMAGES = ROOT / "data" / "raw" / "invoices" / "fatura2_selected" / "images"
DEFAULT_OUT = ROOT / "data" / "ocr_eval_kaggle" / "fatura2_test45_ocr_eval.zip"
CODE_FILES = ["ocr_text_metrics.py", "ocr_evaluation.py", "run_paddleocr_eval.py", "README.md"]
FIXED_DATE = (1980, 1, 1, 0, 0, 0)  # deterministic zip bytes


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_zip(test_jsonl: Path, images_dir: Path, out_zip: Path, code_dir: Path = HERE) -> dict:
    out_zip = Path(out_zip).resolve()
    for protected in (Path(test_jsonl).resolve().parent, Path(images_dir).resolve()):
        if out_zip.parent == protected or protected in out_zip.parents:
            raise ValueError(f"refusing to write the zip inside {protected}")
    docs = load_ground_truth(test_jsonl, 45)
    raw_jsonl = Path(test_jsonl).read_bytes()
    entries, manifest_images = [("data/test.jsonl", raw_jsonl)], {}
    for d in docs:
        img = (Path(images_dir) / f"{d['id']}.jpg").read_bytes()
        if _sha(img) != d["image_sha256"]:
            raise ValueError(f"image hash differs from annotation for {d['id']}")
        entries.append((f"data/images/{d['id']}.jpg", img))
        manifest_images[d["id"]] = d["image_sha256"]
    manifest = {"documents": len(docs), "split": "test", "test_jsonl_sha256": _sha(raw_jsonl),
                "images": manifest_images,
                "source": "tasiam/FATURA2-invoices (CC BY 4.0), prepared by scripts/prepare_fatura2.py"}
    entries.append(("data/manifest.json", json.dumps(manifest, indent=1, sort_keys=True).encode()))
    for name in CODE_FILES:
        entries.append((f"code/{name}", (Path(code_dir) / name).read_bytes()))
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(entries):
            zi = zipfile.ZipInfo(name, FIXED_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, data)
    return {"zip": str(out_zip), "bytes": out_zip.stat().st_size, "files": len(entries),
            "zip_sha256": _sha(out_zip.read_bytes()), **{k: manifest[k] for k in ("documents", "test_jsonl_sha256")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    print(json.dumps(build_zip(TEST_JSONL, IMAGES, Path(a.out)), indent=1))


if __name__ == "__main__":
    main()
