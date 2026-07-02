# Optional Extensions

## 1. Model comparison

Download the large captioning model:

```bash
python scripts/download_models.py --model-set advanced
```

Run the app once with base and once with large, then compare captions in the report.

## 2. OCR for text-heavy images

Add OCR with EasyOCR or Tesseract to read text inside images. This helps with signs, documents, menus, and screenshots.

## 3. Speech output

Use a text-to-speech library to read English and French captions aloud. This turns the project into an accessibility assistant.

## 4. More languages

Replace the translation model with a multilingual translation model such as NLLB if you want more target languages.

## 5. Error gallery

Create a report table with columns:

- Image
- Generated caption
- Correct description
- Error type
- Explanation

This is one of the easiest ways to impress teachers because it shows critical analysis.
