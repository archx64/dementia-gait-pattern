"""
GRU sequence model over per-frame feet keypoints -> 26 Vicon gait parameters.

v2 fixes two leakage issues present in train_pytorch_model.py's LOSO pipeline:

  1. Per-fold epoch-selection leakage: v1 picked each fold's "best" checkpoint
     by watching that fold's own held-out (test) loss every epoch. Here, each
     run (every LOSO fold, and the final production model) instead carves a
     dedicated validation subject out of its own training pool for early
     stopping -- the test/held-out subject's labels are never looked at until
     the single final evaluation.

  2. Cross-fold "best model" leakage: v1 saved whichever LOSO fold happened to
     score best on its held-out subject as the deployable checkpoint, which
     cherry-picks a model based on one subject's test performance. Here, LOSO
     is used ONLY to produce an aggregate generalization estimate (no model
     is kept from it). The deployable model is a single, separately trained
     run on the full 14-subject training pool -- there is no "pick the best
     of several" step, so this leakage is impossible by construction.

Subject '15_Song' is held out from everything above and used exactly once, at
the very end, as the true unseen test set.
"""

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from tqdm import tqdm

DATASET_DIR = "/home/aicenter/Dev/dementia-gait-pattern/output_mahidol/ml_dataset"
DATASET_PATH = os.path.join(DATASET_DIR, "dataset.npz")
MANIFEST_PATH = os.path.join(DATASET_DIR, "manifest.csv")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_gait_gru_v2.pt")

TEST_SUBJECT = "15_Song"

INPUT_SIZE = 12
HIDDEN_SIZE = 24
OUTPUT_SIZE = 26
EPOCHS = 450
LR = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 69
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GatedRecurrentUnit(nn.Module):
    """readout="last" predicts from the GRU state after the final frame;
    "mean" from the GRU output averaged over all real frames - gait
    parameters are averages over strides, and with "last" the final strides
    dominate (real data, leave-one-subject-out: nMAE ~0.60 vs ~0.73)."""

    def __init__(self, input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, output_size=OUTPUT_SIZE, readout="last"):
        super().__init__()
        self.readout = readout
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, h_n = self.gru(packed)
        if self.readout == "last":
            return self.head(h_n[-1])
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        mask = (torch.arange(x.shape[1], device=x.device)[None] < lengths.to(x.device)[:, None]).float()
        return self.head((out * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))


def pad_batch(seqs):
    lengths = torch.tensor([s.shape[0] for s in seqs])
    maxlen = int(lengths.max().item())
    batch = torch.zeros(len(seqs), maxlen, seqs[0].shape[1], dtype=torch.float32)
    for i, s in enumerate(seqs):
        batch[i, : s.shape[0]] = torch.from_numpy(s.astype(np.float32))
    return batch, lengths


def masked_mse(pred, target, mask):
    diff = (pred - target) ** 2 * mask
    return diff.sum() / mask.sum().clamp(min=1)


def compute_norm_stats(idx, sequences, targets):
    """Normalization stats from `idx` only -- callers must exclude validation
    and test subjects so no leakage enters via feature/target scaling."""
    train_concat = np.concatenate([sequences[i] for i in idx], axis=0)
    in_mean, in_std = train_concat.mean(0), train_concat.std(0) + 1e-6
    tgt_train = targets[idx]
    tgt_mean = np.nanmean(tgt_train, axis=0)
    tgt_std = np.nanstd(tgt_train, axis=0) + 1e-6
    return in_mean, in_std, tgt_mean, tgt_std


def make_batch(idx, sequences, targets_filled, target_mask, in_mean, in_std, tgt_mean, tgt_std):
    seqs = [(sequences[i] - in_mean) / in_std for i in idx]
    batch, lengths = pad_batch(seqs)
    tgt = (targets_filled[idx] - tgt_mean) / tgt_std
    mask = target_mask[idx].astype(np.float32)
    return (
        batch.to(DEVICE),
        lengths,
        torch.from_numpy(tgt.astype(np.float32)).to(DEVICE),
        torch.from_numpy(mask).to(DEVICE),
    )


@torch.no_grad()
def predict_chunked(model, sequences, idx, in_mean, in_std, tgt_mean, tgt_std, batch_size=512):
    """Denormalized predictions for sequences[idx], in bounded-size chunks."""
    model.eval()
    out = []
    for start in range(0, len(idx), batch_size):
        batch, lengths = pad_batch([(sequences[i] - in_mean) / in_std for i in idx[start:start + batch_size]])
        out.append(model(batch.to(DEVICE), lengths).cpu().numpy())
    return np.concatenate(out, axis=0) * tgt_std + tgt_mean


# ---- evaluation on the real Vicon-labelled data (shared by the synthetic-training scripts) ----
# Gait-event timing outputs whose synthetic labels don't transfer to Vicon's
# (r ~ 0 even when the same analyzer runs on real keypoints).
TIMING_PARAMS = ["Opposite Foot Off", "Opposite Foot Contact", "Foot Off", "Single Support", "Double Support",
                 "Limp Index"]


def timing_column_indices(columns) -> list:
    return [j for j, c in enumerate(columns) if c.split("_", 1)[1] in TIMING_PARAMS]


def nmae(pred, Y, real_std, columns=None) -> float:
    """Mean over outputs (or the given column indices) of MAE / real std."""
    per_col = np.nanmean(np.abs(pred - Y), axis=0) / real_std
    return float(np.nanmean(per_col if columns is None else per_col[columns]))


def column_table(pred, Y, cols, syn_label_mean) -> pd.DataFrame:
    """Per output: MAE, signed bias, correlation, constant baseline, label gap."""
    rows = []
    for j, col in enumerate(cols):
        ok = ~np.isnan(Y[:, j])
        y, p = Y[ok, j], pred[ok, j]
        err = p - y
        rows.append({
            "column": col,
            "real_mean": y.mean(),
            "real_std": y.std(),
            "syn_label_mean": syn_label_mean[j],
            "label_gap_std": (syn_label_mean[j] - y.mean()) / y.std(),
            "mae": np.abs(err).mean(),
            "const_syn_mae": np.abs(syn_label_mean[j] - y).mean(),
            "bias": err.mean(),
            "mae_debiased": np.abs(err - err.mean()).mean(),
            "r": np.corrcoef(p, y)[0, 1] if p.std() > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def loso_linear_correction(pred, Y, groups, use_columns=None):
    """For each subject: fit y = a + b * pred per output on all OTHER
    subjects, apply it to this subject. Outputs not in use_columns (indices)
    get the other subjects' mean instead (i.e. the model is not used)."""
    out = np.full(Y.shape, np.nan)
    use = set(range(Y.shape[1]) if use_columns is None else use_columns)
    for subject in np.unique(groups):
        test, train = groups == subject, groups != subject
        for j in range(Y.shape[1]):
            ok = train & ~np.isnan(Y[:, j]) & ~np.isnan(pred[:, j])
            if j not in use or ok.sum() < 3:
                out[test, j] = np.nanmean(Y[train, j])
                continue
            slope, intercept = np.polyfit(pred[ok, j], Y[ok, j], 1)
            out[test, j] = intercept + slope * pred[test, j]
    return out


def loso_constant(Y, groups):
    """Each subject predicted by the mean of all other subjects."""
    out = np.full(Y.shape, np.nan)
    for subject in np.unique(groups):
        out[groups == subject] = np.nanmean(Y[groups != subject], axis=0)
    return out


def find_manifest(dataset_path):
    """<stem>_manifest.csv (written by prepare_real_dataset.py) or
    manifest.csv next to the dataset, whichever exists."""
    stem = os.path.splitext(dataset_path)[0]
    for candidate in (f"{stem}_manifest.csv", os.path.join(os.path.dirname(dataset_path), "manifest.csv")):
        if os.path.exists(candidate):
            return candidate
    return None


def subjects_for(dataset_path, n_rows, manifest_path=None):
    """Per-trial subject ids from the dataset's manifest, or None."""
    path = manifest_path or find_manifest(dataset_path)
    if path is None:
        return None
    manifest = pd.read_csv(path)
    if "subject" not in manifest.columns or len(manifest) != n_rows:
        return None
    return manifest["subject"].values


def train_one_run(Xtr, Ltr, Ytr, Mtr, Xval, Lval, Yval, Mval):
    """Trains a fresh model, checkpointing on VALIDATION loss only -- the
    caller's test/held-out set (a LOSO fold's subject, or Song) never
    influences which epoch's weights get kept."""
    model = GatedRecurrentUnit().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_state, best_val_loss = None, float("inf")
    for _ in range(EPOCHS):
        model.train()
        opt.zero_grad()
        pred = model(Xtr, Ltr)
        loss = masked_mse(pred, Ytr, Mtr)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = masked_mse(model(Xval, Lval), Yval, Mval).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, best_state, best_val_loss


def evaluate(model, X, L, tgt_mean, tgt_std, targets, idx, target_cols, mae_acc=None):
    model.eval()
    with torch.no_grad():
        pred = model(X, L).cpu().numpy()
    pred_denorm = pred * tgt_std + tgt_mean
    true = targets[idx]

    col_maes = {}
    for j, col in enumerate(target_cols):
        valid = ~np.isnan(true[:, j])
        if valid.sum() == 0:
            continue
        mae = np.mean(np.abs(pred_denorm[valid, j] - true[valid, j]))
        col_maes[col] = mae
        if mae_acc is not None:
            mae_acc[col].append(mae)
    return col_maes


def print_mae_table(title, fold_maes, target_cols):
    print(f"\n{title}")
    print(f"{'Parameter':<28} {'MAE':>10} {'folds':>7}")
    for col in target_cols:
        vals = fold_maes[col]
        if vals:
            print(f"{col:<28} {np.mean(vals):>10.4f} {len(vals):>7}")


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    d = np.load(DATASET_PATH, allow_pickle=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    sequences = d["sequences"]
    targets = d["targets"].astype(np.float32)
    target_cols = d["target_columns"]
    groups = manifest["subject"].values

    target_mask = ~np.isnan(targets)
    targets_filled = np.nan_to_num(targets, nan=0.0)

    assert TEST_SUBJECT in groups, f"{TEST_SUBJECT} not found in manifest"
    song_idx = np.where(groups == TEST_SUBJECT)[0]
    pool_subjects = sorted(np.unique(groups[groups != TEST_SUBJECT]).tolist())
    n_pool = len(pool_subjects)
    print(f"Held-out final test subject: {TEST_SUBJECT} ({len(song_idx)} trials)")
    print(f"Training pool: {n_pool} subjects -> {pool_subjects}")

    def batch_for(idx, in_mean, in_std, tgt_mean, tgt_std):
        return make_batch(idx, sequences, targets_filled, target_mask, in_mean, in_std, tgt_mean, tgt_std)

    # ------------------------------------------------------------------
    # Step 1: LOSO over the 14 training-pool subjects -- reporting only.
    # No model is kept from this loop (fixes leakage #2): its only purpose
    # is an unbiased estimate of how well this training recipe generalizes
    # to an unseen subject, now that epoch-selection no longer peeks at the
    # fold's own test subject (fixes leakage #1).
    # ------------------------------------------------------------------
    fold_maes = {col: [] for col in target_cols}

    for i, held_out in enumerate(tqdm(pool_subjects, desc="LOSO folds (14 training-pool subjects)")):
        test_idx = np.where(groups == held_out)[0]

        val_subject = pool_subjects[(i + 1) % n_pool]
        train_subjects = [s for s in pool_subjects if s not in (held_out, val_subject)]
        train_idx = np.where(np.isin(groups, train_subjects))[0]
        val_idx = np.where(groups == val_subject)[0]

        in_mean, in_std, tgt_mean, tgt_std = compute_norm_stats(train_idx, sequences, targets)

        Xtr, Ltr, Ytr, Mtr = batch_for(train_idx, in_mean, in_std, tgt_mean, tgt_std)
        Xval, Lval, Yval, Mval = batch_for(val_idx, in_mean, in_std, tgt_mean, tgt_std)
        Xte, Lte, Yte, Mte = batch_for(test_idx, in_mean, in_std, tgt_mean, tgt_std)

        model, _, _ = train_one_run(Xtr, Ltr, Ytr, Mtr, Xval, Lval, Yval, Mval)
        evaluate(model, Xte, Lte, tgt_mean, tgt_std, targets, test_idx, target_cols, mae_acc=fold_maes)

    print_mae_table(
        f"LOSO generalization estimate across {n_pool} training-pool subjects "
        f"({TEST_SUBJECT} never touched):",
        fold_maes, target_cols,
    )

    # ------------------------------------------------------------------
    # Step 2: final production model. Trained once on the full 14-subject
    # pool (minus one validation subject for early stopping) -- there is no
    # "pick the best of several" step, so leakage #2 cannot occur here by
    # construction. Song is not involved in any part of this training run.
    # ------------------------------------------------------------------
    final_val_subject = pool_subjects[0]
    final_train_subjects = [s for s in pool_subjects if s != final_val_subject]
    final_train_idx = np.where(np.isin(groups, final_train_subjects))[0]
    final_val_idx = np.where(groups == final_val_subject)[0]

    in_mean, in_std, tgt_mean, tgt_std = compute_norm_stats(final_train_idx, sequences, targets)

    Xtr, Ltr, Ytr, Mtr = batch_for(final_train_idx, in_mean, in_std, tgt_mean, tgt_std)
    Xval, Lval, Yval, Mval = batch_for(final_val_idx, in_mean, in_std, tgt_mean, tgt_std)

    print(f"\nTraining final production model on {len(final_train_subjects)} subjects "
          f"(validation subject for early stopping: {final_val_subject})")
    final_model, final_state, final_val_loss = train_one_run(Xtr, Ltr, Ytr, Mtr, Xval, Lval, Yval, Mval)
    print(f"Final model best validation loss: {final_val_loss:.4f}")

    # ------------------------------------------------------------------
    # Step 3: the one and only time Song is used -- final, unbiased scoring.
    # ------------------------------------------------------------------
    Xsong, Lsong, _, _ = batch_for(song_idx, in_mean, in_std, tgt_mean, tgt_std)
    song_maes = {col: [] for col in target_cols}
    evaluate(final_model, Xsong, Lsong, tgt_mean, tgt_std, targets, song_idx, target_cols, mae_acc=song_maes)
    print_mae_table(f"Held-out test set ({TEST_SUBJECT}) performance -- final, unbiased:", song_maes, target_cols)

    torch.save({
        "model_state_dict": final_state,
        "input_size": INPUT_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "output_size": OUTPUT_SIZE,
        "in_mean": in_mean,
        "in_std": in_std,
        "tgt_mean": tgt_mean,
        "tgt_std": tgt_std,
        "target_columns": target_cols,
        "train_subjects": final_train_subjects,
        "val_subject": final_val_subject,
        "test_subject": TEST_SUBJECT,
        "val_loss": final_val_loss,
    }, MODEL_PATH)
    print(f"\nSaved final production model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
