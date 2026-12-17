# Deploying on a Hugging Face Space

For whoever creates the Space (the repository owner does not deploy it). Nothing here has been
uploaded, and **none of it has been tested on a real Space**; see "Not verified" at the end.

## Where the model comes from
The model weights are not in Git and not on Hugging Face. They are a ZIP attached to a GitHub Release:

- Tag: `model-v1.0.0` (the Release must be published before the Space can start)
- URL: `https://github.com/shreeyyaa/data-extraction-ai/releases/download/model-v1.0.0/deai_layoutlmv3_release.zip`
- SHA-256: `eaa4eb79108c25225dd7c266aa3caa60c2c8fb58e6ba8b662c877dc219f6677d`
- Size: 468,557,645 bytes (about 447 MiB)

The ZIP holds six files at its root: `config.json`, `model.safetensors`, `processor_config.json`,
`tokenizer_config.json`, `tokenizer.json`, `deai_preprocessing.json`.
At startup `app.py` runs `prepare_models`, which downloads the ZIP **only if one of these files is missing**, checks
its SHA-256 **before extracting**, extracts only those six names, validates all six and then loads the model.

## Steps
1. Create a new **Gradio** Space on **CPU basic** hardware (no GPU; the code and pins are CPU-only).
2. Put the contents of this GitHub repository into the Space repository.
3. Copy these three files from `deploy/huggingface/` to the **root** of the Space repository, replacing any
   existing file of the same name:

   | Copy | To | Purpose |
   |---|---|---|
   | `deploy/huggingface/README.md` | `README.md` | Space metadata: `sdk: gradio`, `sdk_version: 6.33.1`, `python_version: "3.12"`, `app_file: app.py` |
   | `deploy/huggingface/requirements.txt` | `requirements.txt` | CPU-only pins (torch/torchvision `+cpu`, transformers, PaddlePaddle, PaddleOCR) |
   | `deploy/huggingface/packages.txt` | `packages.txt` | apt packages OpenCV needs: `libgl1`, `libglib2.0-0` |

   The Space README replaces the project README inside the Space only; the GitHub README is unchanged.
4. In the Space **Settings -> Variables and secrets**, add these **variables** (they are not secrets):

   | Name | Value |
   |---|---|
   | `DEAI_NER_PATH` | `models/deai_layoutlmv3` |
   | `DEAI_MODEL_URL` | `https://github.com/shreeyyaa/data-extraction-ai/releases/download/model-v1.0.0/deai_layoutlmv3_release.zip` |
   | `DEAI_MODEL_SHA256` | `eaa4eb79108c25225dd7c266aa3caa60c2c8fb58e6ba8b662c877dc219f6677d` |
   | `DEAI_DEVICE` | `cpu` |
   | `DEAI_OCR_USE_GPU` | `false` |

5. The Space builds and starts with `python app.py` (Gradio serves on port 7860). Startup needs outbound
   internet: it downloads the model ZIP (about 447 MiB) and PaddleOCR's own OCR models, both once per container start.
   Expect a slow first start (on a local CPU PaddleOCR's first call took about 76 s).
6. If the model files are wrong or missing, the app stops with a message naming the problem: a wrong or
   missing hash, a non-https URL, a duplicate file name inside the ZIP, or a missing file. Nothing is extracted on a hash mismatch.

## If the ZIP is rebuilt
Any rebuild changes the SHA-256. Compute it (`certutil -hashfile deai_layoutlmv3_release.zip SHA256` on Windows,
`sha256sum` on Linux) and update `DEAI_MODEL_SHA256` here, in the Space variables and in the project README.

## Not verified
- The install of `deploy/huggingface/requirements.txt` was resolved with `pip install --dry-run` on Windows only; it has not
  been installed on Linux or on a Space. Linux x86-64 CPU wheels exist for the pinned packages.
- Whether the Space accepts `python_version: "3.12"` and `sdk_version: 6.33.1`, and honours `--extra-index-url` in
  `requirements.txt` (Hugging Face documents neither), is unconfirmed. If the build log shows CUDA packages, the extra index was ignored.
- Whether `libgl1` and `libglib2.0-0` are enough for OpenCV and PaddleOCR on the Space image.
- The download has been tested only from a local `file://` copy of the ZIP, not from a published GitHub Release URL.
- A free Space has no persistent storage, so the model is downloaded again after every restart.
- No extraction accuracy has been measured; the model was tried on a few sample invoices only.
