"""Fetch the model weights from a release ZIP when the local model directory is incomplete.

Used for deployments (for example a Hugging Face Space) where the weights are not part of the Git
repository. With the files already in place this does nothing and never touches the network.
The ZIP is verified against a SHA-256 you supply *before* anything is extracted.
"""

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from ..config import Settings
from ..logging_config import get_logger

log = get_logger(__name__)

# The six files a LayoutLMv3 model directory needs for inference.
REQUIRED_MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "deai_preprocessing.json",
)
MAX_ZIP_BYTES = 2 * 1024**3  # GitHub release assets are limited to 2 GiB
CHUNK = 1024 * 1024


class ModelDownloadError(RuntimeError):
    """The model archive could not be downloaded, verified or unpacked."""


def missing_model_files(model_dir: Path) -> list[str]:
    """Required files that are absent or empty."""
    model_dir = Path(model_dir)
    return [f for f in REQUIRED_MODEL_FILES
            if not (model_dir / f).is_file() or (model_dir / f).stat().st_size == 0]


def uses_another_model_type(model_dir: Path) -> bool:
    """True if the directory's config.json names a model type other than LayoutLMv3 (e.g. a BERT checkpoint).

    Those need different files, so the six-file check and the download do not apply to them."""
    config = Path(model_dir) / "config.json"
    try:
        model_type = json.loads(config.read_text(encoding="utf-8")).get("model_type")
    except (OSError, ValueError, AttributeError):
        return False  # no or unreadable config: the type is unknown, treat it as LayoutLMv3
    return model_type is not None and model_type != "layoutlmv3"


def _open(url: str):
    parsed = urlparse(url)
    if parsed.scheme == "https":
        return urllib.request.urlopen(url, timeout=60)  # noqa: S310  (https only, checked above)
    if parsed.scheme == "file":  # a local archive, used by the tests and for offline setups
        return open(url2pathname(parsed.path), "rb")
    raise ModelDownloadError(f"DEAI_MODEL_URL must be an https:// URL (or file://), got {parsed.scheme or 'none'}://")


def _download(url: str, dest: Path) -> str:
    """Stream the archive to `dest`, return its SHA-256."""
    digest, size = hashlib.sha256(), 0
    try:
        with _open(url) as src, dest.open("wb") as out:
            while chunk := src.read(CHUNK):
                size += len(chunk)
                if size > MAX_ZIP_BYTES:
                    raise ModelDownloadError(f"The model archive is larger than {MAX_ZIP_BYTES} bytes; aborting.")
                digest.update(chunk)
                out.write(chunk)
    except ModelDownloadError:
        raise
    except OSError as e:  # URLError, HTTPError, timeouts and local file errors
        raise ModelDownloadError(f"Could not download the model archive: {e}") from e
    return digest.hexdigest()


def _unpack(archive: Path, staging: Path) -> None:
    """Copy only the expected file names out of the ZIP, from its root or one folder deep.

    Names are matched, never used as paths, so an entry like ../x cannot write outside `staging`."""
    seen: dict[str, str] = {}
    try:
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                parts = [p for p in info.filename.replace("\\", "/").split("/") if p]
                if info.is_dir() or not parts or len(parts) > 2 or parts[-1] not in REQUIRED_MODEL_FILES:
                    continue
                if ".." in parts:
                    continue
                if parts[-1] in seen:  # the same required name in two places: which one is meant is unknowable
                    raise ModelDownloadError(
                        f"The model archive contains {parts[-1]} more than once "
                        f"({seen[parts[-1]]} and {info.filename}); refusing to choose one.")
                seen[parts[-1]] = info.filename
                with z.open(info) as src, (staging / parts[-1]).open("wb") as out:
                    shutil.copyfileobj(src, out, CHUNK)
    except zipfile.BadZipFile as e:
        raise ModelDownloadError("The downloaded file is not a valid ZIP archive.") from e


def ensure_model_files(model_dir: Path, url: str | None, sha256: str | None) -> bool:
    """Make sure `model_dir` holds all six model files. True if a download was needed.

    Present files are kept as they are (a committed deai_preprocessing.json is not overwritten);
    only missing or empty ones are filled from the archive. Raises ModelDownloadError on any problem.
    """
    model_dir = Path(model_dir)
    missing = missing_model_files(model_dir)
    if not missing or uses_another_model_type(model_dir):
        return False
    if not url:
        log.warning("Model files missing in %s (%s) and DEAI_MODEL_URL is not set", model_dir, ", ".join(missing))
        return False  # existing behaviour: the model loader reports the missing files
    expected = (sha256 or "").strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ModelDownloadError("DEAI_MODEL_SHA256 (64 hex characters) is required together with DEAI_MODEL_URL.")

    model_dir.mkdir(parents=True, exist_ok=True)
    log.info("Model files missing (%s): downloading the model archive", ", ".join(missing))
    with tempfile.TemporaryDirectory(prefix="deai_model_", dir=model_dir.parent) as tmp:
        archive, staging = Path(tmp) / "model.zip", Path(tmp) / "staging"
        staging.mkdir()
        actual = _download(url, archive)
        if actual != expected:  # nothing has been extracted yet
            raise ModelDownloadError(f"SHA-256 mismatch: expected {expected}, downloaded file is {actual}.")
        _unpack(archive, staging)
        still = [f for f in missing if not (staging / f).is_file() or (staging / f).stat().st_size == 0]
        if still:
            raise ModelDownloadError(f"The model archive does not contain: {', '.join(still)}")
        for name in missing:  # only now does anything reach the model directory
            shutil.move(str(staging / name), str(model_dir / name))
    left = missing_model_files(model_dir)
    if left:
        raise ModelDownloadError(f"Model files are still missing after extraction: {', '.join(left)}")
    log.info("Model files ready in %s", model_dir)
    return True


def prepare_models(settings: Settings) -> bool:
    """Run before ExtractionPipeline.from_settings. Does nothing unless a NER model path is configured."""
    if not settings.ner_path:
        return False
    return ensure_model_files(settings.ner_path, settings.model_url, settings.model_sha256)
