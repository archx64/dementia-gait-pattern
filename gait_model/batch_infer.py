"""
Batch-run infer_pytorch_model_v2.py's GaitGRU checkpoint over every skeleton
CSV in a directory and collect all predictions into one wide CSV (one row
per input trial, one column per predicted gait parameter).

The subject name for each row is just the input CSV's filename stem, which
already follows date_gender_(back/go/TUG)_p{N}_r{N} (e.g.
21-07_Female_TUG_p10_r1).

Usage:
    python gait_model/batch_infer.py \
        --skeleton-dir output_meeting/skeleton \
        --checkpoint web/models/1bc5319db65140fb86e6bdeca4d54c55.pt \
        --out output_meeting/gait_predictions.csv
"""

import argparse
import glob
import os

import pandas as pd

from infer_pytorch_model_v2 import load_checkpoint, load_feet_keypoints_csv, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skeleton-dir", default="output_meeting/skeleton",
        help="Directory of skeleton CSVs to run inference on.",
    )
    parser.add_argument(
        "--checkpoint", default="web/models/1bc5319db65140fb86e6bdeca4d54c55.pt",
        help="Path to the trained GaitGRU checkpoint (.pt).",
    )
    parser.add_argument(
        "--out", default="output_meeting/gait_predictions.csv",
        help="Path to write the combined results CSV.",
    )
    args = parser.parse_args()

    model, ckpt = load_checkpoint(model_path=args.checkpoint)
    target_cols = list(ckpt["target_columns"])
    print(
        f"Loaded checkpoint trained on {len(ckpt['train_subjects'])} subjects "
        f"(val_subject={ckpt['val_subject']}, test_subject={ckpt['test_subject']})"
    )

    csv_paths = sorted(glob.glob(os.path.join(args.skeleton_dir, "*.csv")))
    if not csv_paths:
        raise SystemExit(f"No CSV files found in {args.skeleton_dir}")

    rows = []
    for csv_path in csv_paths:
        subject = os.path.splitext(os.path.basename(csv_path))[0]
        try:
            sequence = load_feet_keypoints_csv(csv_path)
        except ValueError as exc:
            print(f"SKIP {subject}: {exc}")
            continue
        result = predict(model, ckpt, sequence)
        row = {"Subject": subject}
        row.update(result)
        rows.append(row)
        print(f"done: {subject}  ({len(rows)}/{len(csv_paths)})")

    df = pd.DataFrame(rows, columns=["Subject"] + target_cols)
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nSaved {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
