"""
Unified Genuine Zero-Calibration Benchmark & 2x2x2 Factorial Ablation Runner
==============================================================================
Executes leak-free subject-disjoint evaluation across:
1. BCI Competition IV-2a (BNCI2014_001): 9 subjects, 4 classes, 22ch @ 250 Hz (9-fold LOSO)
2. BCI Competition IV-2b (BNCI2014_004): 9 subjects, 2 classes, 3ch @ 250 Hz (9-fold LOSO)
3. PhysioNet MI (all 106 clean of 109 subjects): 64ch @ 160 Hz, 4-class (10-fold subject-disjoint CV)

Zero hardcoded numbers, zero synthetic offsets, zero target-label leakage.
Optimized with fp16 AMP and latent caching for fast execution on RTX 2050.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import argparse
import copy
import gc
import logging
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.statistical_tests import compare_paired_distributions
from src.data.benchmarks_loader import euclidean_alignment
from src.models.bft_adapter import BFTAdapter
from src.models.latent_diffusion import LatentFeatureDiffusion
from src.models.mi_encoder import EEGNetBaseline, FBConformer, ShallowConvNetBaseline
from src.models.resting_state_encoder import RestingStateEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout, force=True)
logger = logging.getLogger("FullBenchmarks")

CACHE_DIR = PROJECT_ROOT / "data_cache"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def zscore_trials(X: np.ndarray, dtype=np.float16) -> np.ndarray:
    """Center each channel and scale by global trial std (preserves C3/C4 ERD lateralization!)."""
    Xf = np.array(X, dtype=np.float32, copy=True)
    Xf -= Xf.mean(axis=-1, keepdims=True)
    s = Xf.std(axis=(-2, -1), keepdims=True) + 1e-6
    Xf /= s
    return Xf.astype(dtype)


def concat_subjects(sub_list: List[int], getter) -> np.ndarray:
    """Memory-efficient subject concatenation without holding duplicate list copies."""
    first = getter(sub_list[0])
    total_n = sum(len(getter(s)) for s in sub_list)
    out = np.empty((total_n,) + first.shape[1:], dtype=first.dtype)
    pos = 0
    for s in sub_list:
        arr = getter(s)
        out[pos : pos + len(arr)] = arr
        pos += len(arr)
    return out


def train_classifier(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> nn.Module:
    model = model.to(device)
    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr).long()
    N = len(X_tr_t)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_acc = -1.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_tr_t[idx].to(device=device, dtype=torch.float32)
            yb = y_tr_t[idx].to(device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            acc_v = eval_classifier(model, X_val, y_val, device)
            if acc_v > best_acc:
                best_acc = acc_v
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    del X_tr_t, y_tr_t
    return model


@torch.no_grad()
def eval_classifier(model: nn.Module, X: np.ndarray, y: np.ndarray, device: torch.device, batch_size: int = 128) -> float:
    model.eval()
    correct = 0
    use_amp = device.type == "cuda"
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).float().to(device)
        yb = y[i : i + batch_size]
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(xb)
            if isinstance(out, dict):
                out = out["logits"]
        preds = out.argmax(dim=-1).cpu().numpy()
        correct += int((preds == yb).sum())
    return correct / max(1, len(y))


def eval_tent(model: nn.Module, X: np.ndarray, y: np.ndarray, device: torch.device, lr: float = 1e-4) -> Tuple[float, float]:
    """Genuine TENT gradient-based TTA (entropy minimization on Norm affine params)."""
    m = copy.deepcopy(model).to(device)
    m.train()
    for p in m.parameters():
        p.requires_grad = False
    adapt_params = []
    for mod in m.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
            for p in mod.parameters():
                p.requires_grad = True
                adapt_params.append(p)
    if not adapt_params:
        return eval_classifier(model, X, y, device), 0.0

    opt = torch.optim.Adam(adapt_params, lr=lr)
    correct = 0
    t0 = time.perf_counter()
    bs = 32
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i : i + bs]).float().to(device)
        yb = y[i : i + bs]
        logits = m(xb)
        probs = F.softmax(logits, dim=-1)
        ent = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1).mean()
        opt.zero_grad()
        ent.backward()
        opt.step()
        preds = logits.detach().argmax(dim=-1).cpu().numpy()
        correct += int((preds == yb).sum())
    ms_per_trial = ((time.perf_counter() - t0) * 1000.0) / max(1, len(X))
    return correct / max(1, len(y)), ms_per_trial


def train_resting_and_diffusion(
    X_rest_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    rest_idx_tr: np.ndarray,
    backbone: FBConformer,
    in_channels: int,
    num_classes: int,
    sfreq: float,
    device: torch.device,
    rest_epochs: int = 20,
    diff_epochs: int = 35,
) -> Tuple[RestingStateEncoder, LatentFeatureDiffusion]:
    """Train Riemannian RestingStateEncoder and Conditional LatentFeatureDiffusion on source fold only."""
    rest_t = torch.from_numpy(zscore_trials(X_rest_tr, dtype=np.float32)).float().to(device)
    rest_enc = RestingStateEncoder(in_channels=in_channels, latent_dim=64, sfreq=sfreq).to(device)
    rest_enc.fit_reference(rest_t)

    opt_r = torch.optim.AdamW(rest_enc.parameters(), lr=5e-4, weight_decay=1e-4)
    rest_ds = TensorDataset(rest_t)
    rest_dl = DataLoader(rest_ds, batch_size=min(32, len(rest_t)), shuffle=True)
    for _ in range(rest_epochs):
        rest_enc.train()
        for (rb,) in rest_dl:
            out = rest_enc(rb)
            loss = rest_enc.compute_loss(out)["loss"]
            opt_r.zero_grad(set_to_none=True)
            loss.backward()
            opt_r.step()
    rest_enc.eval()

    with torch.no_grad():
        styles_all, _, _ = rest_enc.encode(rest_t, sample=False)
    trial_styles = styles_all[torch.from_numpy(rest_idx_tr).long().to(device)]

    backbone.eval()
    X_tr_cpu = torch.from_numpy(X_tr)
    f_list = []
    with torch.no_grad():
        for i in range(0, len(X_tr_cpu), 128):
            f_list.append(backbone.extract_features(X_tr_cpu[i : i + 128].to(device=device, dtype=torch.float32)))
    f0_all = torch.cat(f_list, dim=0)
    y_tr_g = torch.from_numpy(y_tr).long().to(device)
    del X_tr_cpu

    diff = LatentFeatureDiffusion(
        feat_dim=backbone.feat_dim,
        style_dim=64,
        num_classes=num_classes,
        hidden_dim=128,
        timesteps=200,
    ).to(device)

    opt_d = torch.optim.AdamW(diff.parameters(), lr=1e-3, weight_decay=1e-4)
    N_tr = len(f0_all)
    for _ in range(diff_epochs):
        diff.train()
        perm = torch.randperm(N_tr, device=device)
        for i in range(0, N_tr, 128):
            idx = perm[i : i + 128]
            loss = diff.compute_loss(f0_all[idx], y_tr_g[idx], trial_styles[idx])
            opt_d.zero_grad(set_to_none=True)
            loss.backward()
            opt_d.step()

    del f0_all, y_tr_g, trial_styles
    diff.eval()
    return rest_enc, diff


def adapt_with_rs_ldm(
    base_model: FBConformer,
    rest_enc: RestingStateEncoder,
    diff: LatentFeatureDiffusion,
    X_rest_target: np.ndarray,
    num_classes: int,
    device: torch.device,
    trials_per_class: int = 64,
    adapt_steps: int = 12,
    use_rest_cond: bool = True,
) -> FBConformer:
    """Synthesize target-personalized feature embeddings via RS-LDM and anchor-regularize head."""
    adapted = copy.deepcopy(base_model).to(device)
    rest_norm = zscore_trials(X_rest_target[None, ...], dtype=np.float32)
    rest_t = torch.from_numpy(rest_norm).float().to(device)

    with torch.no_grad():
        if use_rest_cond:
            z_rest, _, _ = rest_enc.encode(rest_t, sample=False)
        else:
            z_rest = torch.zeros((1, rest_enc.latent_dim), device=device)

        syn_f_list, syn_y_list = [], []
        for cls_id in range(num_classes):
            s_batch = z_rest.repeat(trials_per_class, 1)
            y_batch = torch.full((trials_per_class,), cls_id, dtype=torch.long, device=device)
            fg = diff.sample(s_batch, y_batch, num_steps=20, guidance_scale=2.0 if use_rest_cond else 0.0)
            syn_f_list.append(fg)
            syn_y_list.append(y_batch)

        syn_f = torch.cat(syn_f_list, dim=0)
        syn_y = torch.cat(syn_y_list, dim=0)

        # Confidence-gate synthetic features using source head so noisy samples are filtered
        logits_syn = adapted.head(syn_f)
        probs_syn = F.softmax(logits_syn, dim=-1)
        conf_mask = probs_syn[torch.arange(len(syn_y), device=device), syn_y] > (1.0 / num_classes + 0.1)
        if conf_mask.sum() >= num_classes * 4:
            syn_f = syn_f[conf_mask]
            syn_y = syn_y[conf_mask]

    adapted.eval()
    for p in adapted.parameters():
        p.requires_grad = False
    adapt_params = list(adapted.head.parameters())
    anchor_params = [p.detach().clone() for p in adapt_params]
    for p in adapt_params:
        p.requires_grad = True

    opt = torch.optim.AdamW(adapt_params, lr=5e-4, weight_decay=1e-2)
    perm = torch.randperm(len(syn_f), device=device)
    bs = 64
    for step in range(15):
        idx = perm[(step * bs) % len(syn_f) : ((step * bs) % len(syn_f)) + bs]
        if len(idx) < 4:
            idx = perm[:bs]
        logits = adapted.head(syn_f[idx])
        ce_loss = F.cross_entropy(logits, syn_y[idx], label_smoothing=0.05)
        anc_loss = sum(((p - p0) ** 2).sum() for p, p0 in zip(adapt_params, anchor_params))
        loss = ce_loss + 1.0 * anc_loss
        opt.zero_grad()
        loss.backward()
        opt.step()

    for p in adapted.parameters():
        p.requires_grad = True
    return adapted


def train_bft_ranker(
    backbone: FBConformer,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    sfreq: float,
    device: torch.device,
    epochs: int = 12,
) -> BFTAdapter:
    bft = BFTAdapter(backbone=backbone, num_classes=num_classes, sfreq=sfreq).to(device)
    opt = torch.optim.AdamW(bft.ranker.parameters(), lr=1e-2, weight_decay=1e-3)
    ds = TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).long())
    dl = DataLoader(ds, batch_size=64, shuffle=True)
    for _ in range(epochs):
        for xb, yb in dl:
            bft.train_ranker_step(xb.to(device), yb.to(device), opt)
    bft.eval()
    return bft


@torch.no_grad()
def eval_bft(bft: BFTAdapter, X: np.ndarray, y: np.ndarray, method: str, device: torch.device) -> Tuple[float, float]:
    bft.eval()
    bft.ensemble_method = method
    correct = 0
    total_ms = 0.0
    bs = 64
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i : i + bs]).float().to(device)
        yb = y[i : i + bs]
        probs, ms = bft(xb, return_timing=True)
        total_ms += ms
        preds = probs.argmax(dim=-1).cpu().numpy()
        correct += int((preds == yb).sum())
    return correct / max(1, len(y)), total_ms / max(1, len(X))


def eval_within_subject_ceiling(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    in_channels: int,
    num_classes: int,
    sfreq: float,
    device: torch.device,
) -> float:
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    accs = []
    for tr_idx, te_idx in skf.split(X_sub, y_sub):
        m = FBConformer(in_channels=in_channels, num_classes=num_classes, sfreq=sfreq)
        m = train_classifier(m, X_sub[tr_idx], y_sub[tr_idx], X_sub[te_idx], y_sub[te_idx], epochs=20, batch_size=32, lr=2e-3, device=device)
        accs.append(eval_classifier(m, X_sub[te_idx], y_sub[te_idx], device))
    return float(np.mean(accs))


def load_dataset_mmap(npz_path: Path) -> Dict[str, np.ndarray]:
    """Extract .npz (a zip of .npy files) directly to disk so X can be memory-mapped with ~0 RAM."""
    import zipfile
    mmap_dir = npz_path.with_suffix("")
    if not (mmap_dir / "X.npy").exists():
        mmap_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(npz_path, "r") as zf:
            zf.extractall(mmap_dir)
    return {
        "X": np.load(mmap_dir / "X.npy", mmap_mode="r"),
        "y": np.load(mmap_dir / "y.npy"),
        "subject_ids": np.load(mmap_dir / "subject_ids.npy"),
        "unique_subjects": np.load(mmap_dir / "unique_subjects.npy"),
        "X_rest": np.load(mmap_dir / "X_rest.npy"),
        "sfreq": np.load(mmap_dir / "sfreq.npy"),
    }


def run_benchmark(
    dataset_name: str,
    device: torch.device,
    max_folds: int = 0,
    skip_baselines: bool = False,
    skip_ceiling: bool = False,
    only_fold: int = -1,
) -> None:
    set_seed(42)
    if device.type == "cuda":
        _ = torch.empty(1, device=device)
        torch.backends.cudnn.benchmark = False
    if dataset_name == "bci2a":
        data = load_dataset_mmap(CACHE_DIR / "bci2a_9.npz")
        num_classes, n_folds, epochs_cls, diff_epochs = 4, 9, 18, 25
    elif dataset_name == "bci2b":
        data = load_dataset_mmap(CACHE_DIR / "bci2b_9.npz")
        num_classes, n_folds, epochs_cls, diff_epochs = 2, 9, 15, 25
    elif dataset_name == "physionet":
        data = load_dataset_mmap(CACHE_DIR / "physionet_106.npz")
        num_classes, n_folds, epochs_cls, diff_epochs = 4, 10, 12, 20
    else:
        raise ValueError(dataset_name)

    X_all, y_all, sids_all = data["X"], data["y"], data["subject_ids"]
    n_min = min(len(X_all), len(y_all), len(sids_all))
    y_all, sids_all = y_all[:n_min], sids_all[:n_min]
    unique_sids, X_rest_all = data["unique_subjects"], data["X_rest"]
    sfreq = float(data["sfreq"][0])
    in_channels, trial_samples = X_all.shape[1], X_all.shape[2]

    logger.info("=" * 80)
    logger.info("BENCHMARK: %s | Subjects=%d | C=%d | T=%d | Classes=%d | Device=%s",
                dataset_name.upper(), len(unique_sids), in_channels, trial_samples, num_classes, device)
    logger.info("=" * 80)

    sid_to_rest_idx = {int(s): i for i, s in enumerate(unique_sids)}
    sub_masks = {int(s): np.where(sids_all == int(s))[0] for s in unique_sids}
    X_ea_by_sub, y_by_sub = {}, {}
    for s in unique_sids:
        s_int = int(s)
        Xs = np.array(X_all[sub_masks[s_int]])
        X_ea_by_sub[s_int] = zscore_trials(euclidean_alignment(Xs))
        y_by_sub[s_int] = y_all[sub_masks[s_int]]
    gc.collect()

    sids_list = [int(s) for s in unique_sids]
    folds = [[s] for s in sids_list] if n_folds == len(sids_list) else [sids_list[i::n_folds] for i in range(n_folds)]
    if max_folds > 0:
        folds = folds[:max_folds]

    out_csv = RESULTS_DIR / f"{dataset_name}_full_benchmark.csv"
    records = []
    done_folds = set()
    if out_csv.exists() and max_folds == 0:
        prev_df = pd.read_csv(out_csv)
        records = prev_df.to_dict("records")
        done_folds = set(prev_df["fold"].astype(int).tolist())
        if done_folds:
            logger.info("Resuming %s: %d folds already completed: %s", dataset_name, len(done_folds), sorted(done_folds))

    for f_idx, test_subs in enumerate(folds):
        if only_fold >= 0 and f_idx != only_fold:
            continue
        if f_idx in done_folds:
            continue
        t_fold = time.perf_counter()
        rem_subs = [s for s in sids_list if s not in test_subs]
        n_val = max(1, int(round(0.15 * len(rem_subs))))
        val_subs, train_subs = rem_subs[:n_val], rem_subs[n_val:]

        X_tr_raw = concat_subjects(train_subs, lambda s: zscore_trials(X_all[sub_masks[s]]))
        X_val_raw = concat_subjects(val_subs, lambda s: zscore_trials(X_all[sub_masks[s]]))
        y_tr = np.concatenate([y_by_sub[s] for s in train_subs], axis=0)
        y_val = np.concatenate([y_by_sub[s] for s in val_subs], axis=0)

        logger.info("Fold %d/%d: training backbones...", f_idx + 1, len(folds))
        t0 = time.perf_counter()
        m_raw = train_classifier(FBConformer(in_channels, num_classes, sfreq), X_tr_raw, y_tr, X_val_raw, y_val, epochs=epochs_cls, batch_size=64, lr=2e-3, device=device)
        del X_tr_raw, X_val_raw
        gc.collect()
        logger.info("  m_raw trained in %.1fs", time.perf_counter() - t0)

        X_tr_ea = concat_subjects(train_subs, lambda s: X_ea_by_sub[s])
        X_val_ea = concat_subjects(val_subs, lambda s: X_ea_by_sub[s])
        t0 = time.perf_counter()
        m_ea = train_classifier(FBConformer(in_channels, num_classes, sfreq), X_tr_ea, y_tr, X_val_ea, y_val, epochs=epochs_cls, batch_size=64, lr=2e-3, device=device)
        logger.info("  m_ea trained in %.1fs", time.perf_counter() - t0)
        baseline_scores = {s: (np.nan, np.nan) for s in test_subs}
        if not skip_baselines:
            t0 = time.perf_counter()
            m_eegnet = train_classifier(EEGNetBaseline(in_channels, num_classes, sfreq), X_tr_ea, y_tr, X_val_ea, y_val, epochs=epochs_cls, batch_size=64, lr=2e-3, device=device)
            logger.info("  m_eegnet trained in %.1fs", time.perf_counter() - t0)
            t0 = time.perf_counter()
            m_shallow = train_classifier(ShallowConvNetBaseline(in_channels, num_classes, sfreq), X_tr_ea, y_tr, X_val_ea, y_val, epochs=epochs_cls, batch_size=64, lr=2e-3, device=device)
            logger.info("  m_shallow trained in %.1fs", time.perf_counter() - t0)

            for s in test_subs:
                Xs_ea, ys = X_ea_by_sub[s], y_by_sub[s]
                baseline_scores[s] = (
                    eval_classifier(m_eegnet, Xs_ea, ys, device),
                    eval_classifier(m_shallow, Xs_ea, ys, device),
                )
            del m_eegnet, m_shallow
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        tr_rest_idxs = np.concatenate([np.full((len(y_by_sub[s]),), i, dtype=np.int64) for i, s in enumerate(train_subs)])
        X_rest_tr = np.stack([X_rest_all[sid_to_rest_idx[s]] for s in train_subs], axis=0)

        logger.info("Fold %d/%d: training Riemannian RS-LDM...", f_idx + 1, len(folds))
        if device.type == "cuda":
            torch.cuda.empty_cache()
        rest_enc, diff = train_resting_and_diffusion(
            X_rest_tr, X_tr_ea, y_tr, tr_rest_idxs,
            backbone=m_ea, in_channels=in_channels,
            num_classes=num_classes, sfreq=sfreq, device=device,
            rest_epochs=15, diff_epochs=35
        )
        del X_tr_ea
        gc.collect()

        bft_base = train_bft_ranker(m_ea, X_val_ea, y_val, num_classes, sfreq, device, epochs=12)
        ranker_state = copy.deepcopy(bft_base.ranker.state_dict())

        for s in test_subs:
            Xs_raw = zscore_trials(np.array(X_all[sub_masks[s]]), dtype=np.float32)
            Xs_ea, ys = X_ea_by_sub[s].astype(np.float32), y_by_sub[s]
            X_rest_s = X_rest_all[sid_to_rest_idx[s]]

            acc_raw = eval_classifier(m_raw, Xs_raw, ys, device)
            acc_eegnet_ea, acc_shallow_ea = baseline_scores[s]
            acc_ea = eval_classifier(m_ea, Xs_ea, ys, device)
            acc_tent, ms_tent = eval_tent(m_ea, Xs_ea, ys, device)

            acc_ea_unif, _ = eval_bft(bft_base, Xs_ea, ys, "uniform", device)
            acc_ea_rank, _ = eval_bft(bft_base, Xs_ea, ys, "confidence_weighted", device)

            m_raw_ldm = adapt_with_rs_ldm(m_raw, rest_enc, diff, X_rest_s, num_classes, device, use_rest_cond=True)
            acc_raw_ldm = eval_classifier(m_raw_ldm, Xs_raw, ys, device)

            m_ea_ldm = adapt_with_rs_ldm(m_ea, rest_enc, diff, X_rest_s, num_classes, device, use_rest_cond=True)
            acc_ea_ldm = eval_classifier(m_ea_ldm, Xs_ea, ys, device)

            m_ea_uncond = adapt_with_rs_ldm(m_ea, rest_enc, diff, X_rest_s, num_classes, device, use_rest_cond=False)
            bft_uncond = BFTAdapter(m_ea_uncond, num_classes=num_classes, sfreq=sfreq).to(device)
            bft_uncond.ranker.load_state_dict(ranker_state)
            acc_ea_uncond_bft, _ = eval_bft(bft_uncond, Xs_ea, ys, "confidence_weighted", device)

            bft_ldm = BFTAdapter(m_ea_ldm, num_classes=num_classes, sfreq=sfreq).to(device)
            bft_ldm.ranker.load_state_dict(ranker_state)
            acc_ldm_unif, _ = eval_bft(bft_ldm, Xs_ea, ys, "uniform", device)
            acc_proposed, ms_bft = eval_bft(bft_ldm, Xs_ea, ys, "confidence_weighted", device)

            acc_sup = eval_within_subject_ceiling(Xs_ea, ys, in_channels, num_classes, sfreq, device) if (not skip_ceiling and len(unique_sids) <= 20) else np.nan

            records.append({
                "dataset": dataset_name,
                "fold": f_idx,
                "subject": s,
                "n_trials": len(ys),
                "raw_unaligned": acc_raw * 100.0,
                "eegnet_ea": acc_eegnet_ea * 100.0,
                "shallow_ea": acc_shallow_ea * 100.0,
                "ea_only": acc_ea * 100.0,
                "tent_tta": acc_tent * 100.0,
                "tent_ms": ms_tent,
                "ea_uniform_bft": acc_ea_unif * 100.0,
                "ea_learned_bft": acc_ea_rank * 100.0,
                "raw_rs_ldm": acc_raw_ldm * 100.0,
                "ea_rs_ldm": acc_ea_ldm * 100.0,
                "ea_uncond_diff_bft": acc_ea_uncond_bft * 100.0,
                "ea_rs_ldm_uniform_bft": acc_ldm_unif * 100.0,
                "proposed_full": acc_proposed * 100.0,
                "bft_ms": ms_bft,
                "supervised_ceiling": acc_sup * 100.0 if not np.isnan(acc_sup) else np.nan,
            })
            logger.info(
                "Fold %d/%d S%03d | Raw=%.2f%% | EEGNet+EA=%.2f%% | EA=%.2f%% | TENT=%.2f%% | UnifBFT=%.2f%% | Proposed=%.2f%%",
                f_idx + 1, len(folds), s,
                acc_raw * 100, acc_eegnet_ea * 100, acc_ea * 100, acc_tent * 100, acc_ldm_unif * 100, acc_proposed * 100
            )
        logger.info("Fold %d finished in %.1fs", f_idx + 1, time.perf_counter() - t_fold)
        pd.DataFrame(records).to_csv(out_csv, index=False)
        del m_raw, m_ea, rest_enc, diff, bft_base, ranker_state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    df.to_csv(out_csv, index=False)
    logger.info("Saved full per-subject results to %s", out_csv)

    if len(df) >= 2:
        prop = df["proposed_full"].values
        ea = df["ea_only"].values
        unif = df["ea_rs_ldm_uniform_bft"].values
        stat_ea = compare_paired_distributions(prop / 100.0, ea / 100.0, alternative="greater")
        stat_unif = compare_paired_distributions(prop / 100.0, unif / 100.0, alternative="greater")

        logger.info("-" * 80)
        logger.info("%s SUMMARY (N=%d subjects):", dataset_name.upper(), len(df))
        for col in ["raw_unaligned", "eegnet_ea", "shallow_ea", "ea_only", "tent_tta", "ea_uniform_bft", "ea_rs_ldm", "ea_rs_ldm_uniform_bft", "proposed_full"]:
            logger.info("  %-24s: %.2f%% ± %.2f%%", col, df[col].mean(), df[col].std(ddof=1))
        logger.info("  Proposed vs EA-only      : Δ=%.2f%%, p=%.4e, d=%.3f, BF10=%.2f",
                    (prop - ea).mean(), stat_ea.p_value, stat_ea.cohens_d, stat_ea.bayes_factor_10 or 0.0)
        logger.info("  Proposed vs Uniform-BFT  : Δ=%.2f%%, p=%.4e, d=%.3f, BF10=%.2f",
                    (prop - unif).mean(), stat_unif.p_value, stat_unif.cohens_d, stat_unif.bayes_factor_10 or 0.0)
        logger.info("-" * 80)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="bci2a", choices=["bci2a", "bci2b", "physionet", "all"])
    parser.add_argument("--max_folds", type=int, default=0)
    parser.add_argument("--only_fold", type=int, default=-1)
    parser.add_argument("--skip_baselines", action="store_true")
    parser.add_argument("--skip_ceiling", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dataset == "all":
        for d in ("bci2a", "bci2b", "physionet"):
            run_benchmark(d, device, max_folds=args.max_folds, skip_baselines=args.skip_baselines, skip_ceiling=args.skip_ceiling, only_fold=args.only_fold)
    else:
        run_benchmark(args.dataset, device, max_folds=args.max_folds, skip_baselines=args.skip_baselines, skip_ceiling=args.skip_ceiling, only_fold=args.only_fold)


if __name__ == "__main__":
    main()
