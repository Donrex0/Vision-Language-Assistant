# Model Downloads

## Default models

Download all default models:

```bash
python scripts/download_models.py --model-set base
```

This downloads:

```text
Salesforce/blip-image-captioning-base
Salesforce/blip-vqa-base
Helsinki-NLP/opus-mt-en-fr
```

## Manual commands

```bash
huggingface-cli download Salesforce/blip-image-captioning-base --local-dir models/Salesforce--blip-image-captioning-base
huggingface-cli download Salesforce/blip-vqa-base --local-dir models/Salesforce--blip-vqa-base
huggingface-cli download Helsinki-NLP/opus-mt-en-fr --local-dir models/Helsinki-NLP--opus-mt-en-fr
```

## Optional stronger captioning model

```bash
huggingface-cli download Salesforce/blip-image-captioning-large --local-dir models/Salesforce--blip-image-captioning-large
```

Then run:

```bash
export VLA_CAPTION_MODEL=models/Salesforce--blip-image-captioning-large
python app.py
```

Windows PowerShell:

```powershell
$env:VLA_CAPTION_MODEL="models/Salesforce--blip-image-captioning-large"
python app.py
```

## Offline mode

After downloading:

```bash
export VLA_LOCAL_ONLY=1
python app.py
```

Windows PowerShell:

```powershell
$env:VLA_LOCAL_ONLY="1"
python app.py
```
