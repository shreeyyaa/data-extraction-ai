---
title: Data Extraction AI
emoji: 📄
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app.py
pinned: false
---

# Data Extraction AI

Extracts key fields from invoices: PaddleOCR reads the text and its position, and a fine-tuned
LayoutLMv3 model labels the words. Experimental; no extraction accuracy is claimed.

Source code: https://github.com/shreeyyaa/data-extraction-ai

The model weights are not stored in this Space repository. On startup the app downloads them from the
release ZIP named in the `DEAI_MODEL_URL` variable and checks it against `DEAI_MODEL_SHA256`.
