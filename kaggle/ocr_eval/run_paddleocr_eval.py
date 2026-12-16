"""PaddleOCR 3.x evaluation on the 45 FATURA2 test invoices (Kaggle T4, independent of src/).

Typical use (see README.md next to this file):
    python run_paddleocr_eval.py --preflight           # print environment + chosen CUDA wheel index
    python run_paddleocr_eval.py --install             # pip install pinned paddlepaddle-gpu + paddleocr
    python run_paddleocr_eval.py --smoke               # OCR 1 image, print result, write nothing else
    python run_paddleocr_eval.py                       # OCR all 45 images + evaluate
    python run_paddleocr_eval.py --evaluate-only       # re-score saved OCR outputs (CPU, no PaddleOCR)

Reads  : <input>/data/test.jsonl, <input>/data/images/*.jpg, <input>/data/manifest.json  (never written)
Writes : <output>/ocr_outputs/<id>.json, <output>/eval/*.csv|json, <output>/run_metadata.json
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocr_evaluation import evaluate, load_ground_truth, sha256_file  # noqa: E402

# ---- pinned versions (verified against PyPI / the PaddlePaddle wheel index on 2026-12-14; see
# docs/OCR_EVALUATION_GUIDE.md section 2. NOT run on a live Kaggle session by the author.)
PADDLEPADDLE_GPU = "3.3.1"   # linux_x86_64 wheels exist for cp312 and cp313 on the cu118 and cu126 indexes
PADDLEOCR = "3.8.0"          # requires paddlex>=3.8,<3.9 and Python>=3.9
SUPPORTED_PYTHON = {(3, 12), (3, 13)}  # the Python versions the pinned GPU wheels exist for
PADDLE_INDEX = "https://www.paddlepaddle.org.cn/packages/stable/{tag}/"
DEFAULT_OCR_VERSION = "PP-OCRv5"  # explicit: lang='en' alone would silently select PP-OCRv6 in 3.8.0
EXPECTED_DOCS = 45


# ----------------------------------------------------------------------------- environment
def choose_cuda_tag(driver_version: str | None) -> str:
    """Pick the Paddle wheel index from the NVIDIA driver version (CUDA 12.x minor-version
    compatibility needs driver >= 525; CUDA 11.8 needs >= 450). Raises if no GPU/driver."""
    if not driver_version:
        raise RuntimeError("no NVIDIA driver found: enable the GPU (T4) accelerator in the Kaggle notebook")
    m = re.match(r"(\d+)", driver_version.strip())
    if not m:
        raise RuntimeError(f"cannot parse NVIDIA driver version {driver_version!r}")
    major = int(m.group(1))
    if major >= 525:
        return "cu126"
    if major >= 450:
        return "cu118"
    raise RuntimeError(f"NVIDIA driver {driver_version} is too old for the pinned Paddle wheels")


def install_commands(tag: str) -> list[list[str]]:
    py = sys.executable
    return [
        [py, "-m", "pip", "install", f"paddlepaddle-gpu=={PADDLEPADDLE_GPU}",
         "--index-url", PADDLE_INDEX.format(tag=tag), "--extra-index-url", "https://pypi.org/simple"],
        [py, "-m", "pip", "install", f"paddleocr=={PADDLEOCR}"],
    ]


def query_gpu() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=True).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return {}
    name, driver, mem = [x.strip() for x in out[0].split(",")]
    return {"gpu_name": name, "driver_version": driver, "memory": mem, "gpu_count": len(out)}


def preflight() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(), **query_gpu()}
    py = tuple(sys.version_info[:2])
    problems = []
    if py not in SUPPORTED_PYTHON:
        problems.append(f"Python {py[0]}.{py[1]} is not in {sorted(SUPPORTED_PYTHON)} (no pinned GPU wheel)")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        problems.append("the pinned GPU wheels are linux x86_64 only")
    try:
        info["cuda_wheel_index"] = choose_cuda_tag(info.get("driver_version"))
    except RuntimeError as e:
        problems.append(str(e))
    if info.get("gpu_name") and "T4" not in info["gpu_name"]:
        info["warning"] = f"expected a T4, found {info['gpu_name']} (results are unaffected, runtime differs)"
    info["problems"] = problems
    info["pins"] = {"paddlepaddle-gpu": PADDLEPADDLE_GPU, "paddleocr": PADDLEOCR}
    return info


# ----------------------------------------------------------------------------- OCR
def _to_list(x):
    return x.tolist() if hasattr(x, "tolist") else list(x)


def extract_lines(result) -> list[dict]:
    """Normalise one PaddleOCR 3.x result object to [{'text','score','poly'}] in OCR order.

    PaddleOCR 3.x results are dict-like with rec_texts / rec_scores / rec_polys; the same payload is
    under result.json['res'] on some versions. Both are accepted.
    """
    data = result
    js = getattr(result, "json", None)
    if isinstance(js, dict) and "res" in js:
        data = js["res"]
    texts = _to_list(data["rec_texts"])
    scores = _to_list(data["rec_scores"]) if "rec_scores" in data else [None] * len(texts)
    polys = _to_list(data["rec_polys"]) if "rec_polys" in data else [None] * len(texts)
    if not (len(texts) == len(scores) == len(polys)):
        raise ValueError("rec_texts / rec_scores / rec_polys lengths differ")
    return [{"text": str(t), "score": None if s is None else float(s),
             "poly": None if p is None else [[float(a) for a in pt] for pt in _to_list(p)]}
            for t, s, p in zip(texts, scores, polys)]


def build_ocr(ocr_version: str):
    import paddle  # noqa: F401  (fail early if the GPU build is missing)
    from paddleocr import PaddleOCR

    if not paddle.device.is_compiled_with_cuda():
        raise RuntimeError("paddlepaddle was installed without CUDA support")
    return PaddleOCR(
        lang="en", ocr_version=ocr_version, device="gpu:0",
        use_doc_orientation_classify=False,  # do not rotate or unwarp: keep the image as given
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def library_versions() -> dict:
    out = {}
    for name in ("paddlepaddle-gpu", "paddleocr", "paddlex"):
        try:
            from importlib.metadata import version

            out[name] = version(name)
        except Exception:
            out[name] = None
    try:
        import paddle

        out["paddle_cuda"] = paddle.version.cuda()
    except Exception:
        out["paddle_cuda"] = None
    return out


# ----------------------------------------------------------------------------- main
def find_input_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    hits = sorted(Path("/kaggle/input").glob("**/data/test.jsonl"))  # layout depth differs between Kaggle UIs
    if len(hits) == 1:
        return hits[0].parent.parent
    if len(hits) > 1:
        raise FileNotFoundError(f"several input datasets contain data/test.jsonl: {hits}; pass --input-dir")
    raise FileNotFoundError("input dataset not found: pass --input-dir")


def verify_inputs(inp: Path) -> tuple[list[dict], dict]:
    gt = load_ground_truth(inp / "data" / "test.jsonl", EXPECTED_DOCS)
    manifest = json.loads((inp / "data" / "manifest.json").read_text(encoding="utf-8"))
    if sha256_file(inp / "data" / "test.jsonl") != manifest["test_jsonl_sha256"]:
        raise ValueError("test.jsonl does not match the manifest hash")
    for d in gt:
        img = inp / "data" / "images" / f"{d['id']}.jpg"
        if sha256_file(img) != manifest["images"][d["id"]] or d["image_sha256"] != manifest["images"][d["id"]]:
            raise ValueError(f"image hash mismatch for {d['id']}")
    return gt, manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir")
    ap.add_argument("--output-dir", default="/kaggle/working/ocr_eval_out")
    ap.add_argument("--ocr-version", default=DEFAULT_OCR_VERSION, choices=["PP-OCRv5", "PP-OCRv6"])
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--evaluate-only", action="store_true")
    a = ap.parse_args(argv)

    if a.preflight or a.install:
        info = preflight()
        print(json.dumps(info, indent=1))
        if info["problems"]:
            print("PREFLIGHT FAILED", file=sys.stderr)
            return 2
        if a.install:
            for cmd in install_commands(info["cuda_wheel_index"]):
                print("+", " ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)
            print("Installed. Start the next step in a NEW cell/process (restart the kernel if paddle was imported).")
        return 0

    inp = find_input_dir(a.input_dir)
    gt, manifest = verify_inputs(inp)
    out = Path(a.output_dir)
    ocr_dir, eval_dir = out / "ocr_outputs", out / "eval"
    protected = (inp / "data" / "test.jsonl", inp / "data" / "images")

    if not a.evaluate_only:
        info = preflight()
        if info["problems"]:
            print(json.dumps(info, indent=1), file=sys.stderr)
            return 2
        ocr = build_ocr(a.ocr_version)
        versions = library_versions()
        targets = gt[:1] if a.smoke else gt
        if not a.smoke:
            ocr_dir.mkdir(parents=True, exist_ok=True)
        ocr.predict(str(inp / "data" / "images" / f"{gt[0]['id']}.jpg"))  # warm-up (model load, cuDNN autotune)
        times = []
        for d in targets:
            img = inp / "data" / "images" / f"{d['id']}.jpg"
            t0 = time.perf_counter()
            results = ocr.predict(str(img))
            dt = time.perf_counter() - t0
            lines = [ln for r in results for ln in extract_lines(r)]
            times.append(dt)
            if a.smoke:
                print(f"{d['id']}: {len(lines)} lines in {dt:.2f}s")
                for ln in lines[:8]:
                    print("  ", ln["score"], repr(ln["text"]))
                return 0
            (ocr_dir / f"{d['id']}.json").write_text(json.dumps({
                "id": d["id"], "image_sha256": manifest["images"][d["id"]], "runtime_s": round(dt, 4),
                "lines": lines}, ensure_ascii=False, indent=1), encoding="utf-8")
        meta = {"environment": info, "libraries": versions, "ocr_version": a.ocr_version,
                "options": {"lang": "en", "device": "gpu:0", "use_doc_orientation_classify": False,
                            "use_doc_unwarping": False, "use_textline_orientation": False},
                "images": len(targets), "mean_runtime_s": round(sum(times) / len(times), 4),
                "total_runtime_s": round(sum(times), 2)}
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    else:
        meta = json.loads((out / "run_metadata.json").read_text(encoding="utf-8")) if (out / "run_metadata.json").exists() else {}

    summary = evaluate(gt, ocr_dir, eval_dir, meta=meta, protected=protected)
    p = summary["primary_bag_of_words_and_order_insensitive"]
    print(json.dumps(p, indent=1))
    print("secondary (order dependent):", summary["secondary_standard_order_dependent"])
    print("results in", eval_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
