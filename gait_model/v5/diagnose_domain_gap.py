"""
Diagnose how well a GaitGRU checkpoint transfers to the real Vicon-labelled
dataset, and why not: per-column error, signed bias, correlation and
constant baselines, plus test-time ablations that attribute the gap to
specific input mismatches (no retraining).

The real set is prepared exactly as in training (the checkpoint's
"preprocessing" spec, see feet_preprocessing.py), then with one
preprocessing step left out at a time. A checkpoint without a spec (trained
on raw coordinates) is evaluated on the recordings as they are.

Pass the RAW real dataset (ml_dataset/dataset.npz) - the ablations need the
unprocessed coordinates. An already-converted dataset is evaluated as given.

Metric: nMAE = mean over the 26 outputs of (MAE / real-target std) -
unitless, lower is better. Reference points: always predicting the
synthetic label mean (what a model that ignores its input would output),
and always predicting the real mean (the best any constant can do; it uses
the test labels, so it is a reference, not a baseline).

If the dataset's manifest (subject ids) is found, it also reports the
leave-one-subject-out correction score: a straight-line correction per
output fitted on 14 subjects and applied to the 15th, for every subject in
turn - the model's worth after the lightest possible use of real data.
For comparison, on the same folds (3 seeds): the GRU trained on real data
only scored 0.735 (canonical inputs) / 0.69 (raw lab coordinates), each
subject predicted by the other subjects' mean 0.78, and the v2 synthetic
checkpoint fine-tuned in finetune_real_loso.py 0.661.

Usage (from the repo root):
    python gait_model/diagnose_domain_gap.py \\
        --checkpoint gait_model/best_gait_gru_synthetic.pt \\
        --real_dataset ml_dataset/dataset.npz --real_fps 25 \\
        --output_csv gait_model/diagnosis.csv
"""

import argparse

import numpy as np
import pandas as pd

from feet_preprocessing import canonicalize, model_inputs, prepare_sequence, spec_from_npz, spec_matches
from infer_pytorch_model_v2 import load_checkpoint
from train_pytorch_model_v2 import (
    DEVICE,
    column_table,
    loso_constant,
    loso_linear_correction,
    nmae,
    predict_chunked,
    subjects_for,
    timing_column_indices,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=str, default="gait_model/best_gait_gru_synthetic.pt")
    parser.add_argument("--real_dataset", type=str, default="ml_dataset/dataset.npz",
                        help="Real Vicon-labelled dataset .npz - preferably the raw one (see module docstring).")
    parser.add_argument("--real_fps", type=float, default=25.0,
                        help="Frame rate of the raw real sequences (default: 25).")
    parser.add_argument("--mirror", type=str, default="auto", choices=["auto", "yes", "no"],
                        help="Is the raw recording's coordinate system mirrored (left foot on the walker's right)? "
                             "Set per recording setup (the Mahidol lab: yes); auto decides per clip (default).")
    parser.add_argument("--manifest", type=str, default=None,
                        help="Manifest with a 'subject' column, for the leave-one-subject-out correction score "
                             "(default: <dataset stem>_manifest.csv or manifest.csv next to --real_dataset).")
    parser.add_argument("--output_csv", type=str, default=None,
                        help="Optional: write the per-column table of the main evaluation here.")
    return parser.parse_args()


# ---------------------------------------------------------------- spec ablations
def spec_transforms(spec, real_fps, mirror="auto"):
    def with_spec(sp, mirror=mirror):
        return lambda s: prepare_sequence(s, real_fps, sp, mirror=mirror)[0]

    variants = [("as trained (full preprocessing)", with_spec(spec))]
    if spec.get("repair_outliers"):
        variants.append(("without glitch repair", with_spec({**spec, "repair_outliers": False})))
    if spec.get("fps"):
        variants.append((f"without {real_fps:g}->{spec['fps']:g} fps", with_spec({**spec, "fps": None})))
    if spec.get("features", "positions") == "walker":
        variants.append(("left/right not corrected", with_spec(spec, mirror="no")))
    elif spec.get("canonicalize"):
        variants.append(("without mirroring to left=+X", with_spec(spec, mirror="no")))
        variants.append(("without canonical coordinates", with_spec({**spec, "canonicalize": False})))
    return variants, "as trained (full preprocessing)"


# ---------------------------------------------------------------- invariance check
def _rigid(s, deg=0.0, shift=(0.0, 0.0)):
    """Rotate the raw recording about the vertical axis through its start and shift it."""
    P = s.reshape(len(s), 4, 3).copy()
    c0 = P[:5, :, [0, 2]].mean((0, 1))
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    P[:, :, [0, 2]] = (P[:, :, [0, 2]] - c0) @ R.T + c0 + np.array(shift)
    return P.reshape(len(s), 12)


def _bend(s, radius=6.0):
    """Bend the walk onto an arc (local step geometry kept), keeping its handedness."""
    c, info = canonicalize(s)
    P = c.reshape(len(c), 4, 3).copy()
    lateral, along = P[:, :, 0], P[:, :, 2]
    phi, r = along / radius, radius - lateral
    P[:, :, 0], P[:, :, 2] = radius - r * np.cos(phi), r * np.sin(phi)
    if info["mirrored"]:
        P[:, :, 0] *= -1
    return P.reshape(len(c), 12)


INVARIANCE_TESTS = [
    ("rotated 90 deg (walks across)", lambda s: _rigid(s, 90)),
    ("rotated 180 deg (walks back)", lambda s: _rigid(s, 180)),
    ("start moved 2 m sideways, 3 m on", lambda s: _rigid(s, 0, (2.0, 3.0))),
    ("rotated 37 deg + moved", lambda s: _rigid(s, 37, (-1.5, 2.0))),
    ("bent into a 6 m-radius curve", lambda s: _bend(s, 6.0)),
]


def predict_all(model, ckpt, seqs):
    return predict_chunked(model, seqs, np.arange(len(seqs)), ckpt["in_mean"], ckpt["in_std"],
                           ckpt["tgt_mean"], ckpt["tgt_std"])


def main():
    args = parse_args()
    model, ckpt = load_checkpoint(model_path=args.checkpoint, device=DEVICE)
    cols = list(ckpt["target_columns"])
    ckpt_spec = ckpt.get("preprocessing")

    d = np.load(args.real_dataset, allow_pickle=True)
    data_spec = spec_from_npz(d)
    seqs = [np.asarray(s, dtype=np.float64) for s in d["sequences"]]
    Y = np.asarray(d["targets"], dtype=np.float64)
    if list(d["target_columns"]) != cols:
        raise SystemExit("target_columns differ between checkpoint and dataset.")
    real_std = np.nanstd(Y, axis=0)

    print(f"Checkpoint: {args.checkpoint}  (preprocessing: {ckpt_spec or 'none - trained on raw coordinates'})")
    print(f"Real set:   {args.real_dataset}  ({len(seqs)} trials, "
          f"{'already preprocessed: ' + str(data_spec) if data_spec else f'raw, {args.real_fps:g} fps'})\n")

    if data_spec is not None:
        if not spec_matches(ckpt_spec, data_spec):
            raise SystemExit("The dataset was preprocessed differently than this checkpoint expects - "
                             "pass the raw dataset instead.")
        # datasets store positions; velocities / walker features are computed at load time
        as_given = lambda s: model_inputs(s, ckpt_spec)
        variants, main_label = [("as given (already preprocessed)", as_given)], "as given (already preprocessed)"
    elif ckpt_spec:
        variants, main_label = spec_transforms(ckpt_spec, args.real_fps, args.mirror)
    else:
        variants, main_label = [("as given (raw coordinates)", lambda s: s)], "as given (raw coordinates)"

    preds = {label: predict_all(model, ckpt, [fn(s) for s in seqs]) for label, fn in variants}
    syn_label_mean = np.asarray(ckpt["tgt_mean"], dtype=np.float64)
    const_syn = np.tile(syn_label_mean, (len(Y), 1))
    const_real = np.tile(np.nanmean(Y, axis=0), (len(Y), 1))

    rows = [(label, preds[label]) for label, _ in variants]
    rows += [("[baseline] always predict synthetic label mean", const_syn),
             ("[reference] always predict real mean", const_real)]
    width = max(len(label) for label, _ in rows) + 2
    print("nMAE (mean over outputs of MAE / real std; lower is better)")
    for label, pred in rows:
        print(f"  {label:<{width}}{nmae(pred, Y, real_std):6.3f}")

    table = column_table(preds[main_label], Y, cols, syn_label_mean)
    print(f"\nPer column, for '{main_label}':")
    print("  label_gap_std = (synthetic label mean - real mean) / real std: a label-definition or population "
          "offset no input fix can remove")
    print("  mae_debiased  = MAE after removing the column's mean bias;  r = correlation with the real labels\n")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    beats = table.loc[table["mae"] < table["const_syn_mae"], "column"].tolist()
    tracks = table.loc[table["r"] > 0.3, "column"].tolist()
    print(f"\nBeats the synthetic-mean baseline on {len(beats)}/{len(cols)} columns: {', '.join(beats) or '-'}")
    print(f"Correlates with real labels (r > 0.3) on {len(tracks)}/{len(cols)}: {', '.join(tracks) or '-'}")

    groups = subjects_for(args.real_dataset, len(Y), args.manifest)
    if groups is None:
        print("\n(No manifest with subject ids found - skipping the leave-one-subject-out correction score; "
              "pass --manifest.)")
    else:
        main_pred = preds[main_label]
        timing = timing_column_indices(cols)
        non_timing = [j for j in range(len(cols)) if j not in timing]
        loso_rows = [
            ("each subject predicted by the other subjects' mean", loso_constant(Y, groups)),
            ("model + straight-line correction, all outputs", loso_linear_correction(main_pred, Y, groups)),
            ("same, timing outputs -> other subjects' mean", loso_linear_correction(main_pred, Y, groups, non_timing)),
        ]
        width = max(len(label) for label, _ in loso_rows) + 2
        print(f"\nLeave-one-subject-out ({len(np.unique(groups))} subjects; fit on the others, score each in turn), "
              f"nMAE - all outputs | {len(non_timing)} non-timing outputs:")
        for label, pred in loso_rows:
            print(f"  {label:<{width}}{nmae(pred, Y, real_std):6.3f} | {nmae(pred, Y, real_std, non_timing):6.3f}")

    if data_spec is None:
        # Same walks, moved / turned / curved in the raw recording, prepared exactly like the main evaluation.
        prepare = dict(variants)[main_label]
        timing = timing_column_indices(cols)
        non_timing = [j for j in range(len(cols)) if j not in timing]
        base = preds[main_label]
        print("\nInvariance - the same walks rotated / moved / curved in the raw recording; how far the predictions "
              "move (mean |change| / real std, non-timing outputs; 0 = unaffected):")
        for label, change in INVARIANCE_TESTS:
            moved = predict_all(model, ckpt, [prepare(change(s)) for s in seqs])
            drift = np.nanmean(np.abs(moved - base) / real_std, axis=0)[non_timing].mean()
            print(f"  {label:<36s}{drift:6.2f}   (nMAE {nmae(moved, Y, real_std):.3f})")

    if args.output_csv:
        table.to_csv(args.output_csv, index=False)
        print(f"\nSaved {args.output_csv}")


if __name__ == "__main__":
    main()
