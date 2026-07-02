# Vision-Language Assistant for Image Understanding

A complete starter project for a Master's-level **Vision-Language Assistant** that combines computer vision and natural language processing.

The prototype supports:

- Image upload
- English image captioning
- French caption generation through English→French translation
- Visual Question Answering (VQA)
- A clean Gradio web interface
- Offline/local model loading after first download
- Evaluation scripts for BLEU, ROUGE-L, optional BERTScore, and human analysis
- Report/presentation support files

---

## 1. Models used

This starter project uses the following default Hugging Face models:

| Task | Model ID | Purpose |
|---|---|---|
| Image captioning | `Salesforce/blip-image-captioning-base` | Generates English captions from uploaded images |
| Visual Question Answering | `Salesforce/blip-vqa-base` | Answers natural-language questions about an image |
| English → French translation | `Helsinki-NLP/opus-mt-en-fr` | Translates generated English captions into French |

Optional upgrade:

| Task | Model ID | When to use |
|---|---|---|
| Better captioning | `Salesforce/blip-image-captioning-large` | Use if you have a good GPU and want a stronger captioning comparison |

The app will automatically use local folders under `models/` if they exist. Otherwise, it will try to download from Hugging Face on first run.

---

## 2. Recommended folder layout after model download

After downloading, your folder should look like this:

```text
vision_language_assistant_project/
├── app.py
├── requirements.txt
├── src/
├── scripts/
├── evaluation/
├── docs/
└── models/
    ├── Salesforce--blip-image-captioning-base/
    ├── Salesforce--blip-vqa-base/
    └── Helsinki-NLP--opus-mt-en-fr/
```

Do not rename the model folders unless you also change the environment variables described below.

---

## 3. Quick start

### Step 1: Create a virtual environment

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If you have a CUDA GPU, install the correct PyTorch build from the official PyTorch website first, then install the rest:

```bash
pip install -r requirements.txt
```

### Step 3: Download the models

Recommended method:

```bash
python scripts/download_models.py --model-set base
```

This downloads the three default models into the `models/` folder.

Caption-only download:

```bash
python scripts/download_models.py --model-set caption-only
```

Advanced optional download:

```bash
python scripts/download_models.py --model-set advanced
```

### Step 4: Run the app

```bash
python app.py
```

Then open the local URL shown in your terminal, usually:

```text
http://127.0.0.1:7860
```

---

## 4. Manual model download commands

If the Python download script fails, use the Hugging Face CLI.

Install CLI support:

```bash
pip install huggingface_hub
```

Download manually:

```bash
huggingface-cli download Salesforce/blip-image-captioning-base --local-dir models/Salesforce--blip-image-captioning-base
huggingface-cli download Salesforce/blip-vqa-base --local-dir models/Salesforce--blip-vqa-base
huggingface-cli download Helsinki-NLP/opus-mt-en-fr --local-dir models/Helsinki-NLP--opus-mt-en-fr
```

Optional stronger captioning model:

```bash
huggingface-cli download Salesforce/blip-image-captioning-large --local-dir models/Salesforce--blip-image-captioning-large
```

---

## 5. Offline mode

After downloading the models, you can force offline/local loading.

Linux/macOS:

```bash
export VLA_LOCAL_ONLY=1
python app.py
```

Windows PowerShell:

```powershell
$env:VLA_LOCAL_ONLY="1"
python app.py
```

---

## 6. Changing models

You can override model paths or IDs with environment variables.

Linux/macOS:

```bash
export VLA_CAPTION_MODEL="models/Salesforce--blip-image-captioning-large"
export VLA_VQA_MODEL="models/Salesforce--blip-vqa-base"
export VLA_TRANSLATION_MODEL="models/Helsinki-NLP--opus-mt-en-fr"
python app.py
```

Windows PowerShell:

```powershell
$env:VLA_CAPTION_MODEL="models/Salesforce--blip-image-captioning-large"
$env:VLA_VQA_MODEL="models/Salesforce--blip-vqa-base"
$env:VLA_TRANSLATION_MODEL="models/Helsinki-NLP--opus-mt-en-fr"
python app.py
```

---

## 7. Run a smoke test

After downloading models:

```bash
python scripts/smoke_test.py
```

This creates a simple synthetic test image and verifies that captioning, translation, and VQA can run.

---

## 8. Evaluation

Edit `evaluation/sample_references.csv` and add real image paths with reference captions.

Example row:

```csv
image_path,references
examples/street.jpg,"[""A man rides a bicycle on a busy street."", ""A cyclist travels along an urban road."" ]"
```

Run:

```bash
python evaluation/evaluate_captions.py --csv evaluation/sample_references.csv --output outputs/evaluation_results.csv
```

For BERTScore:

```bash
python evaluation/evaluate_captions.py --csv evaluation/sample_references.csv --output outputs/evaluation_results.csv --bertscore
```

---

## 9. Recommended demo flow for presentation

1. Upload an image.
2. Generate English caption.
3. Show French translation.
4. Ask a question such as: “What is the person doing?”
5. Show the answer.
6. Open the evaluation tab and discuss metrics.
7. Show one success case and one failure case.

---

## 10. Important limitations to mention in the report

- BLIP may hallucinate objects that are not visible.
- Counting objects can be inaccurate.
- Small objects and text inside images are difficult.
- English→French translation may lose nuance.
- BLEU and ROUGE reward word overlap, not full semantic correctness.
- Human evaluation is still important for image captioning quality.

---

## 11. Project files

```text
app.py                         Main Gradio application
requirements.txt                Python dependencies
.env.example                    Example configuration variables
src/                            Reusable model and pipeline code
scripts/download_models.py      Downloads Hugging Face models locally
scripts/smoke_test.py           Quick functionality test
evaluation/evaluate_captions.py Evaluation script
docs/                           Report, presentation, and architecture notes
models/                         Put downloaded models here
outputs/                        Generated evaluation outputs
```
