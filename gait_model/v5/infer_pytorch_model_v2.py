"""
Run inference with the v2 GaitGRU checkpoint saved by train_pytorch_model_v2.py.

Usage:
    python infer_pytorch_model_v2.py --input sequence.npy
    python infer_pytorch_model_v2.py --csv path/to/skeleton.csv [--fps 25]
    python infer_pytorch_model_v2.py --trial-index 0   # demo; defaults to a held-out Song trial

Checkpoints from train_pytorch_model_synthetic.py carry a "preprocessing"
spec (frame rate + canonical coordinates, see feet_preprocessing.py);
predict() applies it to the raw keypoints, which is why --fps (the
recording's frame rate) matters for them. Checkpoints without a spec take
the raw keypoints unchanged, as before.
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch

from feet_preprocessing import prepare_sequence
from train_pytorch_model_v2 import (
    DATASET_PATH,
    DEVICE,
    MANIFEST_PATH,
    MODEL_PATH,
    SEED,
    TEST_SUBJECT,
    GatedRecurrentUnit,
)

FEET_INDICES = [17, 19, 20, 22]  # L_BigToe, L_Heel, R_BigToe, R_Heel


def load_feet_keypoints_csv(csv_path):
    """Read a skeleton CSV (e.g. output_mahidol/skeleton/*.csv) and extract the
    12 feet-keypoint columns (j17/j19/j20/j22 x,y,z) in the order the model expects."""
    df = pd.read_csv(csv_path)
    cols = [f"j{j}_{ax}" for j in FEET_INDICES for ax in ("x", "y", "z")]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing expected columns: {missing}")
    return df[cols].to_numpy(dtype=np.float32)


def load_checkpoint(model_path=MODEL_PATH, device=DEVICE):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No checkpoint found at {model_path}. Run train_pytorch_model_v2.py first.")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)

    model = GatedRecurrentUnit(
        input_size=ckpt["input_size"],
        hidden_size=ckpt["hidden_size"],
        output_size=ckpt["output_size"],
        readout=ckpt.get("readout", "last"),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def predict(model, ckpt, sequence, device=DEVICE, src_fps=None, mirror="auto"):
    """sequence: np.ndarray of shape (T, input_size) of raw per-frame keypoints,
    recorded at src_fps. src_fps is required for checkpoints with a
    "preprocessing" spec (which this applies first) and ignored otherwise.
    mirror: the recording setup's left/right convention ("yes" if its
    coordinate system is mirrored, i.e. the left foot appears on the walker's
    right; "auto" decides per clip)."""
    spec = ckpt.get("preprocessing")
    if spec:
        if src_fps is None:
            raise ValueError("This checkpoint was trained on preprocessed inputs - pass src_fps, the frame "
                             "rate the keypoints were recorded at.")
        sequence, _ = prepare_sequence(sequence, src_fps, spec, mirror=mirror)
    x = (sequence.astype(np.float32) - ckpt["in_mean"]) / ckpt["in_std"]
    x = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(device)
    lengths = torch.tensor([sequence.shape[0]])

    with torch.no_grad():
        pred = model(x, lengths).cpu().numpy()[0]

    pred_denorm = pred * ckpt["tgt_std"] + ckpt["tgt_mean"]
    return dict(zip(ckpt["target_columns"], pred_denorm))


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    parser = argparse.ArgumentParser(description="Run inference with the v2 GaitGRU checkpoint.")
    parser.add_argument("--input", type=str, default=None, help="Path to a .npy file, shape (T, input_size).")
    parser.add_argument(
        "--csv", type=str, default=None, help="Path to a raw skeleton CSV (e.g. output_mahidol/skeleton/*.csv)."
    )
    parser.add_argument(
        "--trial-index", type=int, default=None,
        help=f"Demo using this trial index from the dataset. Defaults to a trial from the "
             f"held-out test subject ({TEST_SUBJECT}), which this model never saw during training.",
    )
    parser.add_argument(
        "--fps", type=float, default=25.0,
        help="Frame rate of the input keypoints (default: 25). Only used by checkpoints with a "
             "preprocessing spec.",
    )
    parser.add_argument(
        "--mirror", type=str, default="auto", choices=["auto", "yes", "no"],
        help="Is the recording setup's coordinate system mirrored (left foot on the walker's right)? "
             "Set once per setup (the Mahidol lab: yes); auto decides per clip (default).",
    )
    args = parser.parse_args()

    model, ckpt = load_checkpoint()
    print(
        f"Loaded checkpoint trained on {len(ckpt['train_subjects'])} subjects "
        f"(validation subject={ckpt['val_subject']}, held-out test subject={ckpt['test_subject']}), "
        f"val loss={ckpt['val_loss']:.4f}"
    )

    if args.input is not None or args.csv is not None:
        sequence = load_feet_keypoints_csv(args.csv) if args.csv is not None else np.load(args.input)
        result = predict(model, ckpt, sequence, src_fps=args.fps, mirror=args.mirror)
        for col, val in result.items():
            print(f"{col:<28} {val:>10.4f}")
        return

    d = np.load(DATASET_PATH, allow_pickle=True)
    manifest = pd.read_csv(MANIFEST_PATH)

    if args.trial_index is not None:
        trial_index = args.trial_index
    else:
        trial_index = int(np.where(manifest["subject"].values == TEST_SUBJECT)[0][0])

    sequence = d["sequences"][trial_index]
    true_vals = d["targets"].astype(np.float32)[trial_index]
    target_cols = d["target_columns"]
    subject = manifest["subject"].values[trial_index]

    seen_tag = "never seen during training" if subject == TEST_SUBJECT else "may have been used during training"
    print(f"Trial {trial_index} (subject={subject}, {seen_tag})")
    result = predict(model, ckpt, sequence, src_fps=args.fps, mirror=args.mirror)

    print(f"{'Parameter':<28} {'Predicted':>10} {'Actual':>10}")
    for j, col in enumerate(target_cols):
        actual = true_vals[j]
        actual_str = f"{actual:.4f}" if not np.isnan(actual) else "NaN"
        print(f"{col:<28} {result[col]:>10.4f} {actual_str:>10}")


if __name__ == "__main__":
    main()
