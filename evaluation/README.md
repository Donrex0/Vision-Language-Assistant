# Evaluation Guide

This folder contains scripts and templates for evaluating the captioning system.

## Automatic evaluation

Use `sample_references.csv` as the format template.

Each row needs:

- `image_path`: path to an image file
- `references`: JSON list of one or more human reference captions

Run:

```bash
python evaluation/evaluate_captions.py --csv evaluation/sample_references.csv --output outputs/evaluation_results.csv
```

Optional BERTScore:

```bash
python evaluation/evaluate_captions.py --csv evaluation/sample_references.csv --output outputs/evaluation_results.csv --bertscore
```

## Human evaluation

Use `human_eval_template.csv` to score captions manually from 1 to 5.

Recommended criteria:

- Object correctness
- Action correctness
- Attribute correctness
- Fluency
- Completeness

Recommended error types:

- None
- Hallucinated object
- Wrong object
- Wrong action
- Wrong count
- Wrong color/attribute
- Missed important detail
- Translation issue
