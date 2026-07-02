"""Evaluate generated image captions against reference captions.

Input CSV format:
    image_path,references
    examples/street.jpg,"[""A man rides a bicycle."", ""A cyclist is on a road."" ]"

Run:
    python evaluation/evaluate_captions.py --csv evaluation/sample_references.csv --output outputs/evaluation_results.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig
from src.metrics import compute_all_metrics, normalize_references
from src.pipeline import VisionLanguageAssistant


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate image captioning quality.")
    parser.add_argument("--csv", required=True, help="CSV with image_path and references columns.")
    parser.add_argument("--output", default="outputs/evaluation_results.csv", help="Output CSV path.")
    parser.add_argument("--style", default="Short", choices=["Short", "Detailed", "Accessibility"])
    parser.add_argument("--decoding", default="Beam search", choices=["Beam search", "Sampling"])
    parser.add_argument("--bertscore", action="store_true", help="Compute optional BERTScore.")
    args = parser.parse_args()

    input_csv = Path(args.csv)
    output_csv = Path(args.output)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)
    required = {"image_path", "references"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    config = AppConfig.from_env()
    assistant = VisionLanguageAssistant(config=config)

    predictions: list[str] = []
    references: list[list[str]] = []
    rows = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Generating captions"):
        image_path = Path(row["image_path"])
        refs = normalize_references(row["references"])
        if not image_path.exists():
            print(f"Skipping missing image: {image_path}")
            continue

        result = assistant.describe_image(
            image=image_path,
            style=args.style,
            decoding=args.decoding,
            translate_to_french=False,
        )
        pred = result["english_caption"]

        predictions.append(pred)
        references.append(refs)
        rows.append(
            {
                "image_path": str(image_path),
                "prediction": pred,
                "references": json.dumps(refs, ensure_ascii=False),
            }
        )

    if not predictions:
        raise ValueError("No predictions were generated. Check image paths in the CSV file.")

    metrics = compute_all_metrics(predictions, references, include_bertscore=args.bertscore)
    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    result_df = pd.DataFrame(rows)
    for key, value in metrics.items():
        result_df[key] = value
    result_df.to_csv(output_csv, index=False)
    print(f"\nSaved detailed results to: {output_csv}")

    metrics_path = output_csv.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics summary to: {metrics_path}")


if __name__ == "__main__":
    main()
