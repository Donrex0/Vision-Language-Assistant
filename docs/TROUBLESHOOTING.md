# Troubleshooting

## Problem: Model download is slow

The models are large. Use a stable connection. If a download is interrupted, rerun:

```bash
python scripts/download_models.py --model-set base
```

The Hugging Face download utility usually resumes existing files.

## Problem: `sentencepiece` error

Install dependencies again:

```bash
pip install sentencepiece sacremoses
```

## Problem: CUDA out of memory

Use CPU:

```bash
export VLA_DEVICE=cpu
python app.py
```

Or use the base model instead of the large model.

## Problem: App tries to download models even though I downloaded them

Check that folders are named exactly:

```text
models/Salesforce--blip-image-captioning-base
models/Salesforce--blip-vqa-base
models/Helsinki-NLP--opus-mt-en-fr
```

Then run offline:

```bash
export VLA_LOCAL_ONLY=1
python app.py
```

## Problem: Windows cannot run `export`

Use PowerShell syntax:

```powershell
$env:VLA_LOCAL_ONLY="1"
python app.py
```

## Problem: `ModuleNotFoundError: src`

Run commands from the project root folder, not from inside `scripts/` or `evaluation/`.
