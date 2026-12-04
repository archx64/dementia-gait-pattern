"""
Fine-tune a synthetic-pretrained GaitGRU (train_pytorch_model_synthetic.py)
on real Vicon-labelled subjects, scored leave-one-subject-out - the test of
whether synthetic pretraining helps.

For each real subject in turn:
  - test subject: never seen during that round, scored once;
  - validation subject: the next subject in sorted order - picks the epoch
    (lowest validation loss), exactly like train_pytorch_model_v2.py's LOSO;
  - training subjects: all the others.
Every subject is the test subject once, and the out-of-fold predictions for
all trials give one nMAE (mean over outputs of MAE / real std). On these
folds, with 3 seeds: --init scratch (real data only, canonical inputs)
0.735; the v2 synthetic checkpoint fine-tuned from the corrected start
0.661 (head only 0.700, straight-line correction alone 0.714); the v2 recipe
on raw lab coordinates 0.69; each subject predicted by the others' mean 0.78.

Switches (for ablations):
  --init synthetic (default): start from --pretrained, keeping its input
      normalization. All 26 outputs are trained here, including the timing
      outputs masked during synthetic training.
  --start corrected (default) / pretrained, with --init synthetic: first fit
      a straight-line correction per output on the training subjects and
      fold it into the output layer, then fine-tune ("linear probe, then
      fine-tune") - or fine-tune straight from the pretrained predictions.
      The pretrained offsets are several real stds for some outputs, too far
      for small fine-tuning steps to cover (tested on the v2 checkpoint:
      0.77 fine-tuned directly vs 0.71 for the correction alone).
  --init scratch: a fresh model with the same inputs and size - the
      real-only baseline for this exact setup.
  --train_gru (default) / --no-train_gru: fine-tune the whole model, or only
      the output head (fewer weights to fit from ~13 subjects).
  --repeats N: repeat everything with N seeds and report mean +- std - with
      15 subjects the seed alone moves nMAE by about +-0.04, so single runs
      can't separate ablation arms.

For context it also reports the pretrained model as-is and with a
leave-one-subject-out straight-line correction per output. With
--final_output, one more model is trained on all subjects but one (used for
validation) and saved as a regular checkpoint for infer_pytorch_model_v2.py
/ batch_infer.py.

Usage (from the repo root):
    python gait_model/finetune_real_loso.py \\
        --pretrained gait_model/best_gait_gru_synthetic_v3.pt \\
        --real_dataset ml_dataset/dataset_canonical30.npz
"""

import argparse
import copy
import os

import numpy as np
import pandas as pd
import torch
import wandb

from feet_preprocessing import PREPROCESSING, model_inputs, spec_from_npz, spec_matches
from infer_pytorch_model_v2 import load_checkpoint
from train_pytorch_model_v2 import (
    DEVICE,
    OUTPUT_SIZE,
    SEED,
    WEIGHT_DECAY,
    GatedRecurrentUnit,
    loso_constant,
    loso_linear_correction,
    make_batch,
    masked_mse,
    nmae,
    predict_chunked,
    subjects_for,
    timing_column_indices,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pretrained", type=str, default="gait_model/best_gait_gru_synthetic_v3.pt",
                        help="Synthetic-pretrained checkpoint (needed for --init synthetic).")
    parser.add_argument("--init", type=str, default="synthetic", choices=["synthetic", "scratch"],
                        help="Start from --pretrained (default) or from a fresh model (real-only baseline).")
    parser.add_argument("--real_dataset", type=str, default="ml_dataset/dataset_canonical30.npz",
                        help="Converted real dataset (prepare_real_dataset.py).")
    parser.add_argument("--manifest", type=str, default=None,
                        help="Manifest with a 'subject' column (default: <dataset stem>_manifest.csv or "
                             "manifest.csv next to --real_dataset).")
    parser.add_argument("--epochs", type=int, default=450, help="Full-batch epochs per fold (default: 450, as v2).")
    parser.add_argument("--lr", type=float, default=None,
                        help="Adam learning rate (default: 3e-4 for --init synthetic, 1e-3 for scratch, as v2).")
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--start", type=str, default="corrected", choices=["corrected", "pretrained"],
                        help="--init synthetic: fold a per-output straight-line correction (fitted on the "
                             "training subjects) into the output layer before fine-tuning (default), or not.")
    parser.add_argument("--train_gru", action=argparse.BooleanOptionalAction, default=True,
                        help="Fine-tune the GRU too (default) or only the output head.")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Repeat with this many seeds (seed, seed+1, ...) and report mean +- std (default: 3).")
    parser.add_argument("--hidden_size", type=int, default=None,
                        help="--init scratch only (default: the pretrained model's size, else 64).")
    parser.add_argument("--velocities", action=argparse.BooleanOptionalAction, default=None,
                        help="--init scratch with --features positions only (default: whatever the pretrained "
                             "model used, else on).")
    parser.add_argument("--features", type=str, default=None, choices=["walker", "positions"],
                        help="--init scratch only (default: whatever the pretrained model used, else walker).")
    parser.add_argument("--readout", type=str, default=None, choices=["mean", "last"],
                        help="--init scratch only (default: whatever the pretrained model used, else mean).")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output_csv", type=str, default=None,
                        help="Optional: write per-trial out-of-fold predictions here.")
    parser.add_argument("--final_output", type=str, default=None,
                        help="Optional: also train on all subjects but one and save that checkpoint here.")
    parser.add_argument("--wandb_project", type=str, default="kimodo-gait-gru-finetune")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--wandb_mode", type=str, default="offline", choices=["online", "offline", "disabled"])
    return parser.parse_args()


def rewrite_head(model, a, b, syn_mean, syn_std, real_mean, real_std):
    """Make the output layer emit a + b * (its current prediction), in the
    training subjects' target units: o' = (a + b * (o * syn_std + syn_mean) - real_mean) / real_std.
    a = 0, b = 1 keeps the pretrained predictions unchanged."""
    last = model.head[-1]
    to_t = lambda v: torch.as_tensor(np.asarray(v, dtype=np.float32), device=last.bias.device)
    with torch.no_grad():
        last.weight.mul_((to_t(b * syn_std) / to_t(real_std))[:, None])
        last.bias.copy_((to_t(a) + to_t(b) * (last.bias * to_t(syn_std) + to_t(syn_mean)) - to_t(real_mean))
                        / to_t(real_std))


def fit_correction(pred, Y_train, real_mean, skip=()):
    """Per-output straight line y = a + b * prediction, fitted on the training
    trials. Outputs in `skip` (not trained on synthetic data) and outputs
    without a usable fit start from the training mean (b = 0)."""
    a = np.array(real_mean, dtype=np.float64)
    b = np.zeros(len(a))
    for j in range(len(a)):
        ok = ~np.isnan(Y_train[:, j])
        if j in skip or ok.sum() < 3 or np.std(pred[ok, j]) < 1e-9:
            continue
        b[j], a[j] = np.polyfit(pred[ok, j], Y_train[ok, j], 1)
    return a, b


def train_fold(model, tr, va, lr, weight_decay, epochs, train_gru):
    """v2-style full-batch training; keeps the epoch with the lowest validation loss."""
    for p in model.gru.parameters():
        p.requires_grad_(train_gru)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    best_state, best_loss = None, float("inf")
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = masked_mse(model(tr[0], tr[1]), tr[2], tr[3])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = masked_mse(model(va[0], va[1]), va[2], va[3]).item()
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_loss


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    pretrained, ckpt = None, None
    if args.init == "synthetic" or None in (args.hidden_size, args.velocities, args.features, args.readout):
        if os.path.exists(args.pretrained):
            pretrained, ckpt = load_checkpoint(model_path=args.pretrained, device=DEVICE)
        elif args.init == "synthetic":
            raise SystemExit(f"No pretrained checkpoint at {args.pretrained}.")
    spec = dict(ckpt["preprocessing"]) if ckpt and ckpt.get("preprocessing") else dict(PREPROCESSING)
    readout = ckpt.get("readout", "last") if ckpt else "mean"
    if args.init == "scratch":
        spec["features"] = args.features or spec.get("features", "positions" if ckpt else "walker")
        spec["velocities"] = args.velocities if args.velocities is not None else spec.get("velocities", True)
        readout = args.readout or readout
    hidden = ckpt["hidden_size"] if args.init == "synthetic" else (args.hidden_size or (ckpt["hidden_size"] if ckpt else 64))
    lr = args.lr or (3e-4 if args.init == "synthetic" else 1e-3)

    with np.load(args.real_dataset, allow_pickle=True) as d:
        if not spec_matches(spec, spec_from_npz(d)):
            raise SystemExit(f"{args.real_dataset} is preprocessed as {spec_from_npz(d)}, the model expects {spec} - "
                             "convert the raw real dataset with prepare_real_dataset.py.")
        cols = list(d["target_columns"])
        Y = d["targets"].astype(np.float64)
        seqs = [np.asarray(s, dtype=np.float64) for s in d["sequences"]]
    seqs = [np.asarray(model_inputs(s, spec), dtype=np.float32) for s in seqs]
    Y_filled, Y_mask = np.nan_to_num(Y, nan=0.0), ~np.isnan(Y)
    groups = subjects_for(args.real_dataset, len(Y), args.manifest)
    if groups is None:
        raise SystemExit("No manifest with a 'subject' column found - pass --manifest.")
    subjects = sorted(np.unique(groups).tolist())
    real_std = np.nanstd(Y, axis=0)
    timing = timing_column_indices(cols)
    non_timing = [j for j in range(len(cols)) if j not in timing]
    input_size = seqs[0].shape[1]

    run_name = args.wandb_run_name or (f"finetune_{args.init}" + (f"-{args.start}" if args.init == "synthetic" else "")
                                       + f"_{'full' if args.train_gru else 'head'}_h{hidden}"
                                       f"_{spec.get('features', 'positions')}_readout-{readout}_x{args.repeats}")
    wandb.init(project=args.wandb_project, name=run_name, mode=args.wandb_mode,
               config={**vars(args), "lr_used": lr, "hidden_size_used": hidden, "preprocessing": spec,
                       "readout_used": readout,
                       "n_trials": len(Y), "n_subjects": len(subjects)})
    print(f"{args.init} init, {'whole model' if args.train_gru else 'output head only'}, hidden={hidden}, "
          f"input={input_size} {spec.get('features', 'positions')} features, readout {readout}, lr={lr}, {args.epochs} epochs/fold, {len(subjects)} subjects, {len(Y)} trials")

    masked = [cols.index(c) for c in ckpt.get("masked_outputs", [])] if ckpt else []

    def make_model(train_idx, t_mean, t_std):
        """Fresh or pretrained starting model for one fold, with its input normalization."""
        if args.init == "synthetic":
            model = copy.deepcopy(pretrained)
            model.gru.flatten_parameters()  # deepcopy leaves the GRU weights non-contiguous
            in_mean, in_std = ckpt["in_mean"], ckpt["in_std"]
            if args.start == "corrected":
                pred = predict_chunked(model, seqs, train_idx, in_mean, in_std, ckpt["tgt_mean"], ckpt["tgt_std"])
                a, b = fit_correction(pred, Y[train_idx], t_mean, masked)
            else:
                a, b = np.zeros(len(t_mean)), np.ones(len(t_mean))
            rewrite_head(model, a, b, ckpt["tgt_mean"], ckpt["tgt_std"], t_mean, t_std)
        else:
            model = GatedRecurrentUnit(input_size=input_size, hidden_size=hidden, output_size=OUTPUT_SIZE,
                                       readout=readout).to(DEVICE)
            train_concat = np.concatenate([seqs[j] for j in train_idx], axis=0)
            in_mean, in_std = train_concat.mean(0), train_concat.std(0) + 1e-6
        return model, in_mean, in_std

    def run_loso(seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        oof = np.full(Y.shape, np.nan)
        for i, held in enumerate(subjects):
            val_subject = subjects[(i + 1) % len(subjects)]
            test_idx = np.flatnonzero(groups == held)
            val_idx = np.flatnonzero(groups == val_subject)
            train_idx = np.flatnonzero(~np.isin(groups, [held, val_subject]))
            t_mean, t_std = np.nanmean(Y[train_idx], axis=0), np.nanstd(Y[train_idx], axis=0) + 1e-6
            model, in_mean, in_std = make_model(train_idx, t_mean, t_std)
            tr = make_batch(train_idx, seqs, Y_filled, Y_mask, in_mean, in_std, t_mean, t_std)
            va = make_batch(val_idx, seqs, Y_filled, Y_mask, in_mean, in_std, t_mean, t_std)
            model, val_loss = train_fold(model, tr, va, lr, args.weight_decay, args.epochs, args.train_gru)
            oof[test_idx] = predict_chunked(model, seqs, test_idx, in_mean, in_std, t_mean, t_std)
            wandb.log({"seed": seed, "fold": i + 1, "fold_val_loss": val_loss,
                       "fold_test_nmae": nmae(oof[test_idx], Y[test_idx], real_std)})
        return oof

    seeds = [args.seed + k for k in range(args.repeats)]
    runs = []
    for seed in seeds:
        runs.append(run_loso(seed))
        print(f"  seed {seed}: nMAE {nmae(runs[-1], Y, real_std):.3f} "
              f"(non-timing {nmae(runs[-1], Y, real_std, non_timing):.3f})", flush=True)
    oof = np.mean(runs, axis=0)  # ensemble of the repeats

    rows = [("each subject predicted by the other subjects' mean", loso_constant(Y, groups))]
    if pretrained is not None and args.init == "synthetic":
        zero_shot = predict_chunked(pretrained, seqs, np.arange(len(Y)), ckpt["in_mean"], ckpt["in_std"],
                                    ckpt["tgt_mean"], ckpt["tgt_std"])
        use = [j for j in range(len(cols)) if j not in masked]
        rows += [("pretrained model as-is (no real data)", zero_shot),
                 ("pretrained + straight-line correction", loso_linear_correction(zero_shot, Y, groups, use))]
    what = ("fine-tuned" + (" from corrected start" if args.start == "corrected" else "")
            if args.init == "synthetic" else "trained from scratch")
    what += f" ({'whole model' if args.train_gru else 'head only'})"
    rows.append((f"{what}, mean of {len(seeds)} seeds", None))
    rows.append((f"{what}, ensemble of {len(seeds)} seeds", oof))

    width = max(len(label) for label, _ in rows) + 2
    print(f"\nLeave-one-subject-out nMAE - all {len(cols)} outputs | {len(non_timing)} non-timing | {len(timing)} timing:")
    summary = {}
    for label, pred in rows:
        if pred is None:  # mean +- std over the individual seeds
            per_seed = np.array([[nmae(r, Y, real_std), nmae(r, Y, real_std, non_timing), nmae(r, Y, real_std, timing)]
                                 for r in runs])
            m, sd = per_seed.mean(0), per_seed.std(0)
            print(f"  {label:<{width}}{m[0]:6.3f} | {m[1]:6.3f} | {m[2]:6.3f}   (std over seeds "
                  f"{sd[0]:.3f} | {sd[1]:.3f} | {sd[2]:.3f})")
            summary.update({"model_mean_over_seeds/nmae": m[0], "model_mean_over_seeds/nmae_std": sd[0],
                            "model_mean_over_seeds/nmae_non_timing": m[1], "model_mean_over_seeds/nmae_timing": m[2]})
            continue
        scores = (nmae(pred, Y, real_std), nmae(pred, Y, real_std, non_timing), nmae(pred, Y, real_std, timing))
        print(f"  {label:<{width}}{scores[0]:6.3f} | {scores[1]:6.3f} | {scores[2]:6.3f}")
        key = label.split(" (")[0].replace(" ", "_").replace("'", "").replace("+", "plus")
        summary.update({f"{key}/nmae": scores[0], f"{key}/nmae_non_timing": scores[1], f"{key}/nmae_timing": scores[2]})
    print("  (reference, same folds, 3 seeds: real data only 0.735 canonical / 0.69 raw inputs; "
          "v2 synthetic checkpoint fine-tuned from the corrected start 0.661)")
    wandb.summary.update(summary)

    const = rows[0][1]
    per_col = pd.DataFrame({
        "column": cols,
        "mae_other_subjects_mean": np.nanmean(np.abs(const - Y), axis=0),
        "mae_model": np.nanmean(np.abs(oof - Y), axis=0),
        "r_model": [np.corrcoef(oof[~np.isnan(Y[:, j]), j], Y[~np.isnan(Y[:, j]), j])[0, 1] for j in range(len(cols))],
    })
    print("\nPer output (MAE):")
    with pd.option_context("display.width", 200):
        print(per_col.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    wandb.log({"per_output": wandb.Table(dataframe=per_col)})

    if args.output_csv:
        out = pd.DataFrame(oof, columns=[f"pred_{c}" for c in cols])
        out.insert(0, "subject", groups)
        pd.concat([out, pd.DataFrame(Y, columns=[f"true_{c}" for c in cols])], axis=1).to_csv(args.output_csv, index=False)
        print(f"\nSaved out-of-fold predictions to {args.output_csv}")

    if args.final_output:
        val_subject = subjects[0]
        val_idx = np.flatnonzero(groups == val_subject)
        train_idx = np.flatnonzero(groups != val_subject)
        t_mean, t_std = np.nanmean(Y[train_idx], axis=0), np.nanstd(Y[train_idx], axis=0) + 1e-6
        torch.manual_seed(args.seed)
        model, in_mean, in_std = make_model(train_idx, t_mean, t_std)
        tr = make_batch(train_idx, seqs, Y_filled, Y_mask, in_mean, in_std, t_mean, t_std)
        va = make_batch(val_idx, seqs, Y_filled, Y_mask, in_mean, in_std, t_mean, t_std)
        model, val_loss = train_fold(model, tr, va, lr, args.weight_decay, args.epochs, args.train_gru)
        os.makedirs(os.path.dirname(args.final_output) or ".", exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "input_size": input_size,
            "hidden_size": hidden,
            "output_size": OUTPUT_SIZE,
            "in_mean": in_mean,
            "in_std": in_std,
            "tgt_mean": t_mean,
            "tgt_std": t_std,
            "target_columns": cols,
            "train_subjects": [s for s in subjects if s != val_subject],
            "val_subject": val_subject,
            "test_subject": "none - see the leave-one-subject-out estimate of this recipe",
            "val_loss": val_loss,
            "preprocessing": spec,
            "readout": readout,
            "finetune_args": vars(args),
            "loso_nmae": summary,
        }, args.final_output)
        print(f"\nSaved final model (trained on {len(subjects) - 1} subjects, validated on {val_subject}) "
              f"to {args.final_output}")

    wandb.finish()


if __name__ == "__main__":
    main()
