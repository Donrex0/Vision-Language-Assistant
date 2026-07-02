"""Caption evaluation metrics.

This module intentionally keeps metric dependencies simple. CIDEr is discussed in the
report notes, but this starter implementation focuses on BLEU, ROUGE-L, and optional
BERTScore because they are easier to run in a classroom environment.
"""

from __future__ import annotations

import json
from typing import Iterable

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer


def normalize_references(value: str | list[str]) -> list[str]:
    """Parse reference captions from CSV values.

    Accepts either a JSON list string or a single reference caption.
    """
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]

    text = str(value).strip()
    if not text:
        return []

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item) for item in parsed if str(item).strip()]
    except json.JSONDecodeError:
        pass

    return [text]


def _tokenize(text: str) -> list[str]:
    return text.lower().strip().split()


def compute_bleu(predictions: list[str], references: list[list[str]]) -> dict[str, float]:
    """Compute corpus BLEU-1 through BLEU-4."""
    smoothie = SmoothingFunction().method4
    tokenized_refs = [[_tokenize(ref) for ref in refs] for refs in references]
    tokenized_preds = [_tokenize(pred) for pred in predictions]

    return {
        "BLEU-1": corpus_bleu(
            tokenized_refs,
            tokenized_preds,
            weights=(1.0, 0, 0, 0),
            smoothing_function=smoothie,
        ),
        "BLEU-2": corpus_bleu(
            tokenized_refs,
            tokenized_preds,
            weights=(0.5, 0.5, 0, 0),
            smoothing_function=smoothie,
        ),
        "BLEU-3": corpus_bleu(
            tokenized_refs,
            tokenized_preds,
            weights=(1 / 3, 1 / 3, 1 / 3, 0),
            smoothing_function=smoothie,
        ),
        "BLEU-4": corpus_bleu(
            tokenized_refs,
            tokenized_preds,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoothie,
        ),
    }


def compute_rouge_l(predictions: list[str], references: list[list[str]]) -> dict[str, float]:
    """Compute average max-reference ROUGE-L F1."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = []
    for pred, refs in zip(predictions, references):
        if not refs:
            continue
        best = max(scorer.score(ref, pred)["rougeL"].fmeasure for ref in refs)
        scores.append(best)
    return {"ROUGE-L": sum(scores) / len(scores) if scores else 0.0}


def compute_bertscore(predictions: list[str], references: list[list[str]]) -> dict[str, float]:
    """Compute BERTScore F1 using the first reference for each prediction.

    BERTScore is optional because it downloads an additional text model.
    """
    from bert_score import score

    first_refs = [refs[0] if refs else "" for refs in references]
    _, _, f1 = score(predictions, first_refs, lang="en", verbose=False)
    return {"BERTScore-F1": float(f1.mean().item())}


def compute_all_metrics(
    predictions: list[str],
    references: list[list[str]],
    include_bertscore: bool = False,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    metrics.update(compute_bleu(predictions, references))
    metrics.update(compute_rouge_l(predictions, references))
    if include_bertscore:
        metrics.update(compute_bertscore(predictions, references))
    return metrics
