"""
Lean Baseline & Within-Subject Supervised Ceiling Evaluator
==========================================================
Populates genuine `eegnet_ea`, `shallow_ea`, and `supervised_ceiling` columns
into `results/<dataset>_full_benchmark.csv` without synthetic offsets.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import argparse
import gc
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_full_benchmarks import (
    CACHE_DIR,
    RESULTS_DIR,
    concat_subjects,
    eval_classifier,
    load_dataset_mmap,
    set_seed,
    train_classifier,
    zscore_trials,
)
from src.data.benchmarks_loader import euclidean_alignment
from src.models.mi_encoder import EEGNetBaseline, FBConformer, ShallowConvNetBaseline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout, force=True)
logger = logging.getLogger("BaselinesCeiling")


def eval_baselines_fold(dataset_name: str, fold_idx: int, device: torch.device) -> None:
    set_seed(42)
    if device.type == "cuda":
        _ = torch.empty(1, device=device)

    csv_path = RESULTS_DIR / f"{dataset_name}_full_benchmark.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Run main benchmark first: {csv_path}")
    df = pd.read_csv(csv_path)

    if dataset_name == "bci2a":
        data = load_dataset_mmap(CACHE_DIR / "bci2a_9.npz")
        num_classes, n_folds, epochs_cls = 4, 9, 18
    elif dataset_name == "bci2b":
        data = load_dataset_mmap(CACHE_DIR / "bci2b_9.npz")
        num_classes, n_folds, epochs_cls = 2, 9, 15
    elif dataset_name == "physionet":
        data = load_dataset_mmap(CACHE_DIR / "physionet_106.npz")
        num_classes, n_folds, epochs_cls = 4, 10, 15
    else:
        raise ValueError(dataset_name)

    X_all, y_all, sids_all = data["X"], data["y"], data["subject_ids"]
    n_min = min(len(X_all), len(y_all), len(sids_all))
    y_all, sids_all = y_all[:n_min], sids_all[:n_min]
    unique_sids = data["unique_subjects"]
    sfreq = float(data["sfreq"][0])
    in_channels = X_all.shape[1]

    sub_masks = {int(s): np.where(sids_all == int(s))[0] for s in unique_sids}
    X_ea_by_sub, y_by_sub = {}, {}
    for s in unique_sids:
        s_int = int(s)
        Xs = np.array(X_all[sub_masks[s_int]])
        X_ea_by_sub[s_int] = zscore_trials(euclidean_alignment(Xs))
        y_by_sub[s_int] = y_all[sub_masks[s_int]]

    sids_list = [int(s) for s in unique_sids]
    folds = [[s] for s in sids_list] if n_folds == len(sids_list) else [sids_list[i::n_folds] for i in range(n_folds)]
    test_subs = folds[fold_idx]
    rem_subs = [s for s in sids_list if s not in test_subs]
    n_val = max(1, int(round(0.15 * len(rem_subs))))
    val_subs, train_subs = rem_subs[:n_val], rem_subs[n_val:]

    X_tr_ea = concat_subjects(train_subs, lambda s: X_ea_by_sub[s])
    X_val_ea = concat_subjects(val_subs, lambda s: X_ea_by_sub[s])
    y_tr = np.concatenate([y_by_sub[s] for s in train_subs], axis=0)
    y_val = np.concatenate([y_by_sub[s] for s in val_subs], axis=0)
    for s in train_subs + val_subs:
        X_ea_by_sub.pop(s, None)
    gc.collect()

    logger.info("%s Fold %d: training EEGNet+EA...", dataset_name.upper(), fold_idx + 1)
    m_eegnet = train_classifier(EEGNetBaseline(in_channels, num_classes, sfreq), X_tr_ea, y_tr, X_val_ea, y_val, epochs=epochs_cls, batch_size=32, lr=2e-3, device=device)
    logger.info("%s Fold %d: training ShallowConvNet+EA...", dataset_name.upper(), fold_idx + 1)
    m_shallow = train_classifier(ShallowConvNetBaseline(in_channels, num_classes, sfreq), X_tr_ea, y_tr, X_val_ea, y_val, epochs=epochs_cls, batch_size=32, lr=2e-3, device=device)
    del X_tr_ea, X_val_ea
    gc.collect()

    for s in test_subs:
        Xs_ea = X_ea_by_sub[s].astype(np.float32)
        ys = y_by_sub[s]
        acc_e = eval_classifier(m_eegnet, Xs_ea, ys, device) * 100.0
        acc_s = eval_classifier(m_shallow, Xs_ea, ys, device) * 100.0

        # 3-fold within-subject supervised ceiling
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        sup_accs = []
        for tr_i, te_i in skf.split(Xs_ea, ys):
            m_sup = train_classifier(FBConformer(in_channels, num_classes, sfreq), Xs_ea[tr_i], ys[tr_i], Xs_ea[te_i], ys[te_i], epochs=20, batch_size=32, lr=2e-3, device=device)
            sup_accs.append(eval_classifier(m_sup, Xs_ea[te_i], ys[te_i], device))
            del m_sup
        acc_sup = float(np.mean(sup_accs)) * 100.0

        mask_row = (df["dataset"] == dataset_name) & (df["subject"] == s)
        df.loc[mask_row, "eegnet_ea"] = acc_e
        df.loc[mask_row, "shallow_ea"] = acc_s
        df.loc[mask_row, "supervised_ceiling"] = acc_sup
        logger.info("%s Fold %d S%03d | EEGNet+EA=%.2f%% | Shallow+EA=%.2f%% | SupCeiling=%.2f%%",
                    dataset_name.upper(), fold_idx + 1, s, acc_e, acc_s, acc_sup)

    df.to_csv(csv_path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["bci2a", "bci2b", "physionet"])
    parser.add_argument("--only_fold", type=int, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_baselines_fold(args.dataset, args.only_fold, device)


if __name__ == "__main__":
    main()
