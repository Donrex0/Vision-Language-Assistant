# Deployment Guide

## Local Gradio deployment

```bash
python app.py
```

## Hugging Face Spaces deployment

1. Create a new Space on Hugging Face.
2. Choose Gradio as the SDK.
3. Upload:
   - `app.py`
   - `requirements.txt`
   - `src/`
   - `docs/` if desired
4. In Spaces, the models can be downloaded automatically on first run.

For classroom demos, local deployment is often more reliable if the internet is slow.

## Recommended classroom setup

Download models before presentation:

```bash
python scripts/download_models.py --model-set base
```

Then use offline mode:

```bash
export VLA_LOCAL_ONLY=1
python app.py
```
