"""
Version 5 of train_pytorch_model_synthetic.py (version 4): the same, plus
--data_fraction for learning curves. With --data_fraction 1.0 (default) it
trains exactly like version 4.

Train the GaitGRU model on Kimodo synthetic data (train/val split), then
evaluate ONCE on the real Vicon-paired dataset as a held-out test set - a
train-on-synthetic, test-on-real domain-transfer setup, as opposed to
train_pytorch_model_v2.py's leave-one-subject-out training entirely within
the real dataset. Fine-tuning the result on real subjects is a separate
stage: finetune_real_loso.py.

Split:
  - train + val: entirely from --synthetic_dataset (a *_dataset.npz built by
    src/build_gait_model_dataset.py from Kimodo-generated SOMA motion),
    randomly split by --val_frac - by source walk (the dataset's `groups`),
    so several windows cut from one walk never straddle train and val.
    Validation picks the checkpoint (lowest val loss) and drives the
    learning-rate schedule and early stopping. --data_fraction keeps only a
    random share of the generation batches (whole batch folders, read from
    the dataset's manifest) - for learning curves: does generating more
    walks help?
  - test: ALL of --real_dataset (the full real, Vicon-paired dataset) - used
    for final scoring. It is also scored every --real_eval_every epochs for
    monitoring, but never influences training, checkpoint choice or
    normalization statistics.

Both datasets must have gone through the same input preprocessing
(feet_preprocessing.py - frame rate, canonical coordinates): each .npz
records its spec, and a mismatch stops the run before training. Convert
the raw real dataset with prepare_real_dataset.py first. The spec (plus
whether velocities were added) is saved in the checkpoint, so
infer_pytorch_model_v2.predict applies the same preprocessing to new
recordings.

Version 3 components - each can be switched off for an ablation study
(defaults = all on):
  --mask_timing / --no-mask_timing   leave the 12 gait-event timing outputs
      (train_pytorch_model_v2.TIMING_PARAMS: foot off, opposite foot off/contact,
      single/double support, limp index) out of the synthetic loss. Their
      synthetic labels don't correspond to Vicon's (r ~ 0 even when the same
      analyzer runs on real keypoints); they are learned from real data in
      finetune_real_loso.py. Until then this model predicts the synthetic
      label mean for them.
  --features walker (default) / positions   what the model sees. walker:
      each keypoint relative to the feet centre plus its velocity, both as
      (sideways, up, forward) of the walker's current direction - the same
      numbers wherever the walk starts and whichever way it goes, so no
      rotation is needed (feet_preprocessing.walker_features). positions:
      the canonical positions (start at the origin, rotated to walk along +Z).
  --velocities / --no-velocities     with --features positions only: also
      feed each keypoint's velocity (m/s), 12 -> 24 input features (walker
      features always include velocities).
  --readout mean (default) / last     predict from the GRU output averaged
      over all frames, or from its state after the last frame (v2).
  --hidden_size (64; v2: 24), --lr_schedule (plateau; v2: constant),
  --early_stopping_patience (100 epochs; 0 = run all --epochs, as v2).
Label cleaning is a dataset-build option (src/build_gait_model_dataset.py
--heel_strikes / --stride_filter / --reject_flight); the dataset's settings
are logged with the run. To reproduce the v2 run: --features positions
--readout last --no-mask_timing --no-velocities --hidden_size 24 --lr_schedule constant
--early_stopping_patience 0 on a dataset built with --heel_strikes analyzer
--no-stride_filter --no-reject_flight.

Logged to wandb (offline by default): per epoch train/val loss, best val
loss and learning rate; every --real_eval_every epochs the real-test nMAE
(monitoring only); at the end, in the run summary, synthetic-val MAE per
output, real-test nMAE (all outputs and the 14 non-timing ones), per-output
MAE / bias / correlation, the constant baselines, the leave-one-subject-out
straight-line correction score, and a per-output table.

IMPORTANT CAVEAT: this measures how well a model trained purely on
kimodo_gait_analysis.py's own synthetic labels (see
src/npz_to_gru_training_data.py's docstring - these are NOT real Vicon
ground truth) transfers to real gait. A large train/test gap here reflects a
real domain gap between Kimodo's generated motion and real human gait, not
necessarily a broken model - see GAIT_ANALYSIS_VALIDATION.md.

Reuses train_pytorch_model_v2.py's model/data-handling building blocks
(GatedRecurrentUnit, compute_norm_stats, make_batch, masked_mse) - but NOT
its train_one_run/evaluate, which each pack their entire input `idx` into a
single padded tensor and do one full-batch forward+backward pass. That does
not scale to Kimodo's 100,000-sample synthetic sets (a GRU's backward-pass
memory scales with batch_size * seq_len * hidden_size), so this script
trains in shuffled mini-batches (--batch_size) and evaluates in chunks.

Usage (run from the repo root, like batch_infer.py):
    python gait_model/train_pytorch_model_synthetic_v5.py \\
        --synthetic_dataset output/gru_data/kimodo_soma_100k_dataset.npz \\
        --real_dataset ml_dataset/dataset_canonical30.npz \\
        --output gait_model/best_gait_gru_synthetic_v3.pt --data_fraction 0.25
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import wandb

from feet_preprocessing import model_inputs, spec_from_npz, spec_matches
from train_pytorch_model_v2 import (
    DEVICE,
    LR,
    OUTPUT_SIZE,
    SEED,
    WEIGHT_DECAY,
    GatedRecurrentUnit,
    column_table,
    compute_norm_stats,
    find_manifest,
    loso_constant,
    loso_linear_correction,
    make_batch,
    masked_mse,
    nmae,
    predict_chunked,
    print_mae_table,
    subjects_for,
    timing_column_indices,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--synthetic_dataset", type=str, required=True,
        help="Path to a *_dataset.npz built by src/build_gait_model_dataset.py (Kimodo synthetic samples). "
             "Used ENTIRELY for train+val.",
    )
    parser.add_argument(
        "--real_dataset", type=str, default="ml_dataset/dataset_canonical30.npz",
        help="Path to the real Vicon-paired dataset .npz, preprocessed like the synthetic one "
             "(see prepare_real_dataset.py). Used ENTIRELY as the held-out test set.",
    )
    parser.add_argument(
        "--real_manifest", type=str, default=None,
        help="Manifest with a 'subject' column for --real_dataset (default: <dataset stem>_manifest.csv, "
             "else manifest.csv next to it). Used to count subjects and for the leave-one-subject-out score.",
    )
    parser.add_argument("--val_frac", type=float, default=0.1,
                        help="Fraction of synthetic walks held out for validation (default: 0.1).")
    parser.add_argument("--data_fraction", type=float, default=1.0,
                        help="Use only this fraction of the Kimodo generation batches (whole batch folders, "
                             "picked at random with --seed), for learning curves (default: 1.0 = all).")
    parser.add_argument("--batch_size", type=int, default=512,
                        help="Mini-batch size for training and evaluation (default: 512). Lower it on CUDA OOM.")
    parser.add_argument("--epochs", type=int, default=2000,
                        help="Maximum training epochs (default: 2000); early stopping usually ends sooner.")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Random seed (default: {SEED}).")
    parser.add_argument("--output", type=str, default="gait_model/best_gait_gru_synthetic_v3.pt",
                        help="Output checkpoint path (default: gait_model/best_gait_gru_synthetic_v3.pt).")

    v3 = parser.add_argument_group("version 3 components (switch off for ablations)")
    v3.add_argument("--mask_timing", action=argparse.BooleanOptionalAction, default=True,
                    help="Leave the 12 timing outputs out of the synthetic loss (default: on).")
    v3.add_argument("--features", type=str, default="walker", choices=["walker", "positions"],
                    help="walker (default): relative positions + velocities in the walker's own (sideways, up, "
                         "forward) frame - independent of start position and walking direction. positions: "
                         "canonical positions (v2/v3).")
    v3.add_argument("--readout", type=str, default="mean", choices=["mean", "last"],
                    help="Predict from the GRU output averaged over all frames (default) or from the last "
                         "frame's state (v2).")
    v3.add_argument("--velocities", action=argparse.BooleanOptionalAction, default=True,
                    help="--features positions only: add per-keypoint velocities, 12 -> 24 features "
                         "(default: on). Walker features always include them.")
    v3.add_argument("--hidden_size", type=int, default=64, help="GRU hidden units (default: 64; v2: 24).")
    v3.add_argument("--lr", type=float, default=LR, help=f"Adam learning rate (default: {LR}).")
    v3.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY,
                    help=f"Adam weight decay (default: {WEIGHT_DECAY}).")
    v3.add_argument("--lr_schedule", type=str, default="plateau", choices=["plateau", "cosine", "constant"],
                    help="plateau (default): multiply the LR by --lr_factor after --lr_patience epochs without "
                         "a new best val loss; cosine: anneal to 0 over --epochs; constant: v2 behaviour.")
    v3.add_argument("--lr_patience", type=int, default=20, help="Plateau patience in epochs (default: 20).")
    v3.add_argument("--lr_factor", type=float, default=0.5, help="Plateau LR factor (default: 0.5).")
    v3.add_argument("--early_stopping_patience", type=int, default=100,
                    help="Stop after this many epochs without a new best val loss (default: 100; 0 = off).")

    log = parser.add_argument_group("logging")
    log.add_argument("--real_eval_every", type=int, default=50,
                     help="Score the real test set every N epochs, for monitoring only (default: 50; 0 = off).")
    log.add_argument("--wandb_project", type=str, default="kimodo-gait-gru")
    log.add_argument("--wandb_run_name", type=str, default=None,
                     help="wandb run name (default: built from the version 3 switches).")
    log.add_argument("--wandb_mode", type=str, default="offline", choices=["online", "offline", "disabled"],
                     help="wandb mode (default: offline - logs under ./wandb/, sync later with `wandb sync`).")
    return parser.parse_args()


def load_dataset(path: str):
    """All arrays of a dataset .npz (stored canonical-position sequences,
    targets, ...) plus its preprocessing spec and target columns as a list."""
    with np.load(path, allow_pickle=True) as d:
        data = {k: d[k] for k in d.files}
        data["spec"] = spec_from_npz(d)
    data["targets"] = data["targets"].astype(np.float32)
    data["target_columns"] = list(data["target_columns"])
    return data


def to_model_inputs(data: dict, model_spec: dict) -> None:
    """Replace the stored positions by what the model sees (model_spec's
    features), as a 1-D object array of float32 (T, F) sequences."""
    seqs = [model_inputs(np.asarray(s, dtype=np.float64), model_spec) for s in data["sequences"]]
    data["sequences"] = np.array([np.asarray(s, dtype=np.float32) for s in seqs] + [None], dtype=object)[:-1]


def group_split(groups: np.ndarray, val_frac: float, rng: np.random.Generator):
    """(train_idx, val_idx) with whole groups (source walks) on one side."""
    unique = rng.permutation(np.unique(groups))
    n_val = max(1, int(round(len(unique) * val_frac)))
    is_val = np.isin(groups, unique[:n_val])
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def make_scheduler(opt, args):
    if args.lr_schedule == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=args.lr_factor,
                                                          patience=args.lr_patience)
    if args.lr_schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    return None


def train_minibatched(model, train_idx, val_idx, sequences, targets_filled, target_mask,
                       in_mean, in_std, tgt_mean, tgt_std, args, monitor=None):
    """Shuffled mini-batch training; keeps the weights with the lowest
    validation loss; LR schedule and early stopping driven by validation loss.
    monitor(model) -> dict of extra metrics, logged every --real_eval_every epochs."""
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(opt, args)
    rng = np.random.default_rng(args.seed)

    best_state, best_val_loss, best_epoch, since_best = None, float("inf"), 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = train_idx[rng.permutation(len(train_idx))]
        train_loss_sum, n_batches = 0.0, 0
        for start in range(0, len(shuffled), args.batch_size):
            batch_idx = shuffled[start : start + args.batch_size]
            Xb, Lb, Yb, Mb = make_batch(batch_idx, sequences, targets_filled, target_mask, in_mean, in_std, tgt_mean, tgt_std)
            opt.zero_grad()
            loss = masked_mse(model(Xb, Lb), Yb, Mb)
            loss.backward()
            opt.step()
            train_loss_sum += loss.item()
            n_batches += 1

        model.eval()
        val_losses = []
        with torch.no_grad():
            for start in range(0, len(val_idx), args.batch_size):
                chunk = val_idx[start : start + args.batch_size]
                Xb, Lb, Yb, Mb = make_batch(chunk, sequences, targets_filled, target_mask, in_mean, in_std, tgt_mean, tgt_std)
                val_losses.append(masked_mse(model(Xb, Lb), Yb, Mb).item())
        val_loss = float(np.mean(val_losses))

        if val_loss < best_val_loss:
            best_val_loss, best_epoch, since_best = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since_best += 1

        lr = opt.param_groups[0]["lr"]
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

        train_loss = train_loss_sum / n_batches
        entry = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "best_val_loss": best_val_loss,
                 "lr": lr}
        if monitor is not None and args.real_eval_every and epoch % args.real_eval_every == 0:
            entry.update(monitor(model))
        wandb.log(entry)
        extra = "  ".join(f"{k.split('/')[-1]}={v:.3f}" for k, v in entry.items() if k.startswith("monitor_real/"))
        print(f"  epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"best_val={best_val_loss:.4f}  lr={lr:.2e}  {extra}")

        if args.early_stopping_patience and since_best >= args.early_stopping_patience:
            print(f"Early stopping: no new best validation loss for {since_best} epochs "
                  f"(best {best_val_loss:.4f} at epoch {best_epoch}).")
            break

    model.load_state_dict(best_state)
    return model, best_val_loss, best_epoch, epoch


def default_run_name(args, build_info):
    parts = [
        "v3",
        f"h{args.hidden_size}",
        "mask" if args.mask_timing else "nomask",
        args.features if args.features == "walker" else ("pos-vel" if args.velocities else "pos"),
        f"readout-{args.readout}",
        args.lr_schedule,
        f"es{args.early_stopping_patience}",
        f"labels-{build_info.get('heel_strikes', 'analyzer')}" + ("-filtered" if build_info.get("stride_filter") else ""),
    ]
    return "_".join(parts)


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # ---- load; preprocessing must match between train and test ----
    syn = load_dataset(args.synthetic_dataset)
    real = load_dataset(args.real_dataset)
    if not spec_matches(syn["spec"], real["spec"]):
        raise SystemExit(
            "Input preprocessing differs between the datasets - the model would be tested on inputs from a "
            f"different distribution than it was trained on.\n  synthetic: {syn['spec']}\n  real:      {real['spec']}\n"
            "Convert the raw real dataset first, e.g.:\n"
            "  python gait_model/prepare_real_dataset.py --dataset ml_dataset/dataset.npz --src_fps 25 "
            "--output ml_dataset/dataset_canonical30.npz"
        )
    target_cols = syn["target_columns"]
    if real["target_columns"] != target_cols:
        raise SystemExit("Synthetic and real target_columns must match exactly, in the same order.")
    if args.data_fraction < 1:
        batches = pd.read_csv(args.synthetic_dataset.replace("_dataset.npz", "_manifest.csv"))["batch"].to_numpy()
        all_batches = np.unique(batches)
        chosen = np.random.default_rng(args.seed).permutation(all_batches)[:max(1, round(len(all_batches) * args.data_fraction))]
        keep = np.isin(batches, chosen)
        for k in ("sequences", "targets", "groups"):
            syn[k] = syn[k][keep]
        print(f"--data_fraction {args.data_fraction:g}: {len(chosen)} of {len(all_batches)} generation batches")
    model_spec ={**syn["spec"], "features": args.features,
                  "velocities": bool(args.velocities) if args.features == "positions" else True}
    to_model_inputs(syn, model_spec)
    to_model_inputs(real, model_spec)
    input_size = syn["sequences"][0].shape[1]
    assert syn["targets"].shape[1] == OUTPUT_SIZE, f"expected {OUTPUT_SIZE} targets, got {syn['targets'].shape[1]}"

    build_info = json.loads(str(syn["build_info"]))
    timing = timing_column_indices(target_cols)
    non_timing = [j for j in range(len(target_cols)) if j not in timing]
    real_manifest = args.real_manifest or find_manifest(args.real_dataset)
    real_groups = subjects_for(args.real_dataset, len(real["targets"]), real_manifest)
    n_real_subjects = int(len(np.unique(real_groups))) if real_groups is not None else None

    wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name or default_run_name(args, build_info),
        mode=args.wandb_mode,
        config={**vars(args), "input_size": input_size, "output_size": OUTPUT_SIZE, "preprocessing": model_spec,
                "dataset_build": build_info, "masked_outputs": [target_cols[j] for j in timing] if args.mask_timing else []},
    )

    # ---- synthetic data: train + val ----
    n = len(syn["sequences"])
    groups = syn["groups"]
    train_idx, val_idx = group_split(groups, args.val_frac, np.random.default_rng(args.seed))
    print(f"Synthetic data ({args.synthetic_dataset}): {n} samples from {len(np.unique(groups))} walks -> "
          f"{len(train_idx)} train / {len(val_idx)} val, split by walk; input {input_size} features "
          f"({args.features}{' + velocities' if args.features == 'positions' and args.velocities else ''}, "
          f"readout {args.readout}); "
          f"{'12 timing outputs masked' if args.mask_timing else 'all 26 outputs trained'}")
    print(f"Dataset labels: {build_info}")
    wandb.config.update({"n_synthetic_train": len(train_idx), "n_synthetic_val": len(val_idx),
                         "n_real_test": len(real["targets"]), "n_real_subjects": n_real_subjects})

    syn_targets = syn["targets"]
    syn_mask = ~np.isnan(syn_targets)
    if args.mask_timing:
        syn_mask[:, timing] = False
    syn_filled = np.nan_to_num(syn_targets, nan=0.0)

    # Normalization stats from the SYNTHETIC TRAIN split ONLY (anti-leakage).
    in_mean, in_std, tgt_mean, tgt_std = compute_norm_stats(train_idx, syn["sequences"], syn_targets)

    real_Y = real["targets"].astype(np.float64)
    real_std = np.nanstd(real_Y, axis=0)
    real_idx = np.arange(len(real_Y))

    def monitor(model):
        pred = predict_chunked(model, real["sequences"], real_idx, in_mean, in_std, tgt_mean, tgt_std, args.batch_size)
        return {"monitor_real/nmae": nmae(pred, real_Y, real_std),
                "monitor_real/nmae_non_timing": nmae(pred, real_Y, real_std, non_timing)}

    model = GatedRecurrentUnit(input_size=input_size, hidden_size=args.hidden_size, output_size=OUTPUT_SIZE,
                               readout=args.readout).to(DEVICE)
    print(f"\nTraining on synthetic data (device={DEVICE}, hidden={args.hidden_size}, lr={args.lr}, "
          f"schedule={args.lr_schedule}, early stopping patience={args.early_stopping_patience or 'off'})...")
    model, val_loss, best_epoch, last_epoch = train_minibatched(
        model, train_idx, val_idx, syn["sequences"], syn_filled, syn_mask,
        in_mean, in_std, tgt_mean, tgt_std, args, monitor=monitor,
    )
    print(f"Best synthetic validation loss: {val_loss:.4f} (epoch {best_epoch} of {last_epoch} run)")
    wandb.summary.update({"best_epoch": best_epoch, "epochs_run": last_epoch, "best_val_loss": val_loss})

    # ---- synthetic validation: in-domain sanity check (trained outputs only) ----
    val_pred = predict_chunked(model, syn["sequences"], val_idx, in_mean, in_std, tgt_mean, tgt_std, args.batch_size)
    trained = non_timing if args.mask_timing else list(range(len(target_cols)))
    val_maes = {}
    for j in trained:
        ok = ~np.isnan(syn_targets[val_idx, j])
        if ok.any():
            val_maes[target_cols[j]] = [float(np.mean(np.abs(val_pred[ok, j] - syn_targets[val_idx][ok, j])))]
    print_mae_table(f"Synthetic validation set ({len(val_idx)} samples) - in-domain sanity check:",
                    val_maes, list(val_maes))
    wandb.summary.update({f"synthetic_val_mae/{col}": v[0] for col, v in val_maes.items()})

    # ---- real data: the held-out test set ----
    pred = predict_chunked(model, real["sequences"], real_idx, in_mean, in_std, tgt_mean, tgt_std, args.batch_size)
    table = column_table(pred, real_Y, target_cols, np.asarray(tgt_mean, dtype=np.float64))
    print(f"\nReal test set ({args.real_dataset}): {len(real_idx)} trials"
          + (f" across {n_real_subjects} subjects" if n_real_subjects else "")
          + " - never used for training, checkpoint choice or normalization.")
    print_mae_table("REAL Vicon test set - model trained ONLY on synthetic Kimodo data:",
                    {row.column: [row.mae] for row in table.itertuples()}, target_cols)

    const_syn = np.tile(np.asarray(tgt_mean, dtype=np.float64), (len(real_Y), 1))
    const_real = np.tile(np.nanmean(real_Y, axis=0), (len(real_Y), 1))
    scores = {
        "real_test/nmae": nmae(pred, real_Y, real_std),
        "real_test/nmae_non_timing": nmae(pred, real_Y, real_std, non_timing),
        "real_test/baseline_synthetic_label_mean_nmae": nmae(const_syn, real_Y, real_std),
        "real_test/reference_real_mean_nmae": nmae(const_real, real_Y, real_std),
    }
    if real_groups is not None:
        corrected = loso_linear_correction(pred, real_Y, real_groups, non_timing if args.mask_timing else None)
        scores.update({
            "real_test/loso_other_subjects_mean_nmae": nmae(loso_constant(real_Y, real_groups), real_Y, real_std),
            "real_test/loso_corrected_nmae": nmae(corrected, real_Y, real_std),
            "real_test/loso_corrected_nmae_non_timing": nmae(corrected, real_Y, real_std, non_timing),
        })
    print("\nReal test set, nMAE (mean over outputs of MAE / real std; lower is better):")
    for key, value in scores.items():
        print(f"  {key.split('/', 1)[1]:<42s}{value:.3f}")
    if args.mask_timing:
        print("  (timing outputs are masked here, so the model predicts the synthetic label mean for them - "
              "compare the _non_timing numbers, or fine-tune with finetune_real_loso.py)")

    wandb.summary.update(scores)
    for row in table.itertuples():
        wandb.summary.update({f"real_test/mae/{row.column}": row.mae, f"real_test/bias/{row.column}": row.bias,
                              f"real_test/r/{row.column}": row.r})
    wandb.log({f"real_test_mae/{row.column}": row.mae for row in table.itertuples()})
    wandb.log({"real_test/per_output": wandb.Table(dataframe=table)})

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_size": input_size,
        "hidden_size": model.gru.hidden_size,
        "output_size": OUTPUT_SIZE,
        "in_mean": in_mean,
        "in_std": in_std,
        "tgt_mean": tgt_mean,
        "tgt_std": tgt_std,
        "target_columns": target_cols,
        "train_subjects": [f"kimodo_synthetic:{len(train_idx)}_samples"],
        "val_subject": f"kimodo_synthetic:{len(val_idx)}_samples_held_out_for_early_stopping",
        "test_subject": f"real_vicon:{os.path.basename(args.real_dataset)}_ALL_{len(real_idx)}_trials",
        "val_loss": val_loss,
        "preprocessing": model_spec,
        "readout": args.readout,
        "masked_outputs": [target_cols[j] for j in timing] if args.mask_timing else [],
        "dataset_build": build_info,
        "training_args": vars(args),
    }, args.output)
    print(f"\nSaved checkpoint to {args.output} (loads with infer_pytorch_model_v2.py/batch_infer.py; "
          f"fine-tune on real subjects with finetune_real_loso.py)")

    wandb.finish()


if __name__ == "__main__":
    main()
