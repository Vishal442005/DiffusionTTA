"""
Unified Benchmark Data Loaders & Caching for DiffusionTTA
=========================================================
Supports three leak-free zero-calibration benchmarks:
1. PhysioNet EEG Motor Movement/Imagery (all 109 subjects; 106 clean after excluding
   standard corrupted records S088, S092, S100), 64 channels @ 160 Hz, 4 classes + 30s rest.
2. BCI Competition IV-2a (BNCI2014_001), 9 subjects, 22 EEG channels @ 250 Hz, 4 classes
   (left_hand, right_hand, feet, tongue) + unlabelled pre-cue resting baseline.
3. BCI Competition IV-2b (BNCI2014_004), 9 subjects, 3 bipolar EEG channels (C3, Cz, C4)
   @ 250 Hz, 2 classes (left_hand, right_hand) + unlabelled pre-cue resting baseline.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mne
import numpy as np

from src.data.physionet_loader import EXCLUDED_SUBJECTS, STANDARD_CHANNELS, clean_channel_name

logger = logging.getLogger(__name__)


def euclidean_alignment(X: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """
    Scale-invariant Riemannian Euclidean Alignment (He & Wu, IEEE TBME 2020).
    Memory-efficient float32 implementation (accumulates C x C covariance in float64).
    """
    if len(X) == 0:
        return X.astype(np.float32)
    X_f = X.astype(np.float32, copy=True)
    if np.max(np.abs(X_f)) < 1e-2:
        X_f *= 1e6
    N, C, T = X_f.shape
    X_f -= np.mean(X_f, axis=-1, keepdims=True)
    R_bar = np.zeros((C, C), dtype=np.float64)
    for i in range(N):
        xi = X_f[i].astype(np.float64)
        ci = (xi @ xi.T) / float(max(1, T - 1))
        tr = np.trace(ci) / float(C)
        if tr > 1e-12:
            ci /= tr
        R_bar += ci
    R_bar /= float(N)
    reg = max(eps, float(np.trace(R_bar)) * eps / C)
    R_reg = R_bar + reg * np.eye(C, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(R_reg)
    eigvals = np.maximum(eigvals, 1e-8)
    inv_sqrt = (eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T).astype(np.float32)
    X_aligned = np.einsum("ij,njt->nit", inv_sqrt, X_f).astype(np.float32)
    return X_aligned


def build_physionet_cache(
    data_dir: Path,
    cache_path: Path,
    l_freq: float = 0.5,
    h_freq: float = 40.0,
    sfreq: float = 160.0,
    trial_sec: float = 4.0,
    rest_sec: float = 30.0,
) -> Path:
    """Load and cache all valid PhysioNet MI subjects (106 of 109) into compressed .npz."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    trial_samples = int(trial_sec * sfreq)  # 640
    rest_samples = int(rest_sec * sfreq)    # 4800

    all_subjects = [s for s in range(1, 110) if s not in EXCLUDED_SUBJECTS]
    X_list, y_list, sid_list = [], [], []
    rest_map: Dict[int, np.ndarray] = {}

    for sid in all_subjects:
        sub_dir = data_dir / f"S{sid:03d}"
        if not sub_dir.exists():
            logger.warning("Missing folder for S%03d, skipping.", sid)
            continue

        # 1. Resting state (R01, R02)
        rest_segs = []
        for r_id in (1, 2):
            edf_path = sub_dir / f"S{sid:03d}R{r_id:02d}.edf"
            if not edf_path.exists():
                continue
            try:
                raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
                raw.rename_channels({ch: clean_channel_name(ch) for ch in raw.ch_names})
                raw.pick(STANDARD_CHANNELS)
                raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin", verbose=False)
                d = raw.get_data() * 1e6  # to uV
                if d.shape[1] >= rest_samples:
                    start = (d.shape[1] - rest_samples) // 2
                    rest_segs.append(d[:, start : start + rest_samples])
                else:
                    rest_segs.append(np.pad(d, ((0, 0), (0, rest_samples - d.shape[1])), mode="edge"))
            except Exception as e:
                logger.warning("S%03d R%02d rest error: %s", sid, r_id, e)

        if rest_segs:
            rest_map[sid] = np.mean(rest_segs, axis=0).astype(np.float32)
        else:
            rest_map[sid] = np.zeros((64, rest_samples), dtype=np.float32)

        # 2. MI trials (R04, R06, R08, R10, R12, R14)
        sub_X, sub_y = [], []
        for r_id in (4, 6, 8, 10, 12, 14):
            edf_path = sub_dir / f"S{sid:03d}R{r_id:02d}.edf"
            if not edf_path.exists():
                continue
            try:
                raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
                raw.rename_channels({ch: clean_channel_name(ch) for ch in raw.ch_names})
                raw.pick(STANDARD_CHANNELS)
                raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin", verbose=False)
                events, ev_dict = mne.events_from_annotations(raw, verbose=False)
                t1, t2 = ev_dict.get("T1"), ev_dict.get("T2")
                if t1 is None and t2 is None:
                    continue
                mapping = {t1: 0, t2: 1} if r_id in (4, 8, 12) else {t1: 2, t2: 3}
                mapping = {k: v for k, v in mapping.items() if k is not None}
                mask = np.isin(events[:, 2], list(mapping.keys()))
                tgt_ev = events[mask]
                if len(tgt_ev) == 0:
                    continue
                epochs = mne.Epochs(
                    raw, tgt_ev, tmin=0.0, tmax=trial_sec - 1.0 / sfreq,
                    baseline=None, preload=True, verbose=False
                )
                ep = epochs.get_data() * 1e6  # uV
                if ep.shape[2] > trial_samples:
                    ep = ep[:, :, :trial_samples]
                elif ep.shape[2] < trial_samples:
                    ep = np.pad(ep, ((0, 0), (0, 0), (0, trial_samples - ep.shape[2])), mode="edge")
                lbls = np.array([mapping[c] for c in tgt_ev[:, 2]], dtype=np.int64)
                sub_X.append(ep.astype(np.float32))
                sub_y.append(lbls)
            except Exception as e:
                logger.warning("S%03d R%02d MI error: %s", sid, r_id, e)

        if sub_X:
            Xs = np.concatenate(sub_X, axis=0)
            ys = np.concatenate(sub_y, axis=0)
            X_list.append(Xs)
            y_list.append(ys)
            sid_list.append(np.full((len(ys),), sid, dtype=np.int64))

        if sid % 20 == 0 or sid == all_subjects[-1]:
            logger.info("Cached PhysioNet up to S%03d (%d subjects so far)", sid, len(sid_list))

    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    sids_all = np.concatenate(sid_list, axis=0)
    unique_sids = np.array(sorted(list(set(sids_all.tolist()))), dtype=np.int64)
    rest_arr = np.stack([rest_map[int(s)] for s in unique_sids], axis=0)

    np.savez(
        cache_path,
        X=X_all,
        y=y_all,
        subject_ids=sids_all,
        unique_subjects=unique_sids,
        X_rest=rest_arr,
        sfreq=np.array([sfreq], dtype=np.float32),
    )
    logger.info("Saved PhysioNet cache to %s: %d trials across %d subjects.", cache_path, len(y_all), len(unique_sids))
    return cache_path


def _extract_bnci_dataset(
    dataset,
    n_eeg_channels: int,
    class_names: List[str],
    cache_path: Path,
    l_freq: float = 0.5,
    h_freq: float = 40.0,
    sfreq: float = 250.0,
    trial_sec: float = 4.0,
    rest_sec: float = 30.0,
) -> Path:
    """Extract MOABB BNCI dataset (IV-2a or IV-2b) with MI trials and unlabelled pre-cue rest."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    trial_samples = int(trial_sec * sfreq)  # 1000
    rest_samples = int(rest_sec * sfreq)    # 7500

    X_list, y_list, sid_list = [], [], []
    rest_list = []
    unique_sids = list(dataset.subject_list)
    label_map = {name: idx for idx, name in enumerate(class_names)}

    for sid in unique_sids:
        sub_data = dataset.get_data(subjects=[sid])[sid]
        sub_X, sub_y, sub_rest = [], [], []

        for sess_name, runs in sub_data.items():
            for run_name, raw in runs.items():
                raw_copy = raw.copy()
                eeg_picks = mne.pick_types(raw_copy.info, eeg=True, eog=False, stim=False)[:n_eeg_channels]
                raw_copy.pick(eeg_picks)
                raw_copy.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin", verbose=False)

                events, ev_dict = mne.events_from_annotations(raw_copy, verbose=False)
                valid_codes = {ev_dict[k]: label_map[k] for k in class_names if k in ev_dict}
                if not valid_codes:
                    continue
                mask = np.isin(events[:, 2], list(valid_codes.keys()))
                tgt_ev = events[mask]
                if len(tgt_ev) == 0:
                    continue

                # Active MI epochs [0.0, 4.0]s
                epochs = mne.Epochs(
                    raw_copy, tgt_ev, tmin=0.0, tmax=trial_sec - 1.0 / sfreq,
                    baseline=None, preload=True, verbose=False
                )
                ep = epochs.get_data()
                if np.max(np.abs(ep)) < 1e-2:
                    ep = ep * 1e6
                if ep.shape[2] > trial_samples:
                    ep = ep[:, :, :trial_samples]
                elif ep.shape[2] < trial_samples:
                    ep = np.pad(ep, ((0, 0), (0, 0), (0, trial_samples - ep.shape[2])), mode="edge")
                lbls = np.array([valid_codes[c] for c in tgt_ev[:, 2]], dtype=np.int64)
                sub_X.append(ep.astype(np.float32))
                sub_y.append(lbls)

                # Unlabelled pre-cue baseline segments [-1.5, 0.0]s (strictly label-free)
                try:
                    rest_ep = mne.Epochs(
                        raw_copy, tgt_ev, tmin=-1.5, tmax=-1.0 / sfreq,
                        baseline=None, preload=True, verbose=False
                    )
                    rep = rest_ep.get_data()
                    if np.max(np.abs(rep)) < 1e-2:
                        rep = rep * 1e6
                    # Concatenate along time: (C, N_ep * T_pre)
                    rep_cat = np.transpose(rep, (1, 0, 2)).reshape(n_eeg_channels, -1)
                    sub_rest.append(rep_cat)
                except Exception:
                    pass

        Xs = np.concatenate(sub_X, axis=0)
        ys = np.concatenate(sub_y, axis=0)
        X_list.append(Xs)
        y_list.append(ys)
        sid_list.append(np.full((len(ys),), sid, dtype=np.int64))

        if sub_rest:
            rcat = np.concatenate(sub_rest, axis=1)
            if rcat.shape[1] >= rest_samples:
                rcat = rcat[:, :rest_samples]
            else:
                rcat = np.pad(rcat, ((0, 0), (0, rest_samples - rcat.shape[1])), mode="wrap")
            rest_list.append(rcat.astype(np.float32))
        else:
            rest_list.append(np.zeros((n_eeg_channels, rest_samples), dtype=np.float32))

        logger.info("Cached BNCI S%02d: %d trials, rest shape=%s", sid, len(ys), rest_list[-1].shape)

    np.savez(
        cache_path,
        X=np.concatenate(X_list, axis=0),
        y=np.concatenate(y_list, axis=0),
        subject_ids=np.concatenate(sid_list, axis=0),
        unique_subjects=np.array(unique_sids, dtype=np.int64),
        X_rest=np.stack(rest_list, axis=0),
        sfreq=np.array([sfreq], dtype=np.float32),
    )
    logger.info("Saved BNCI cache to %s: %d total trials across %d subjects.", cache_path, sum(len(y) for y in y_list), len(unique_sids))
    return cache_path


def build_bci2a_cache(cache_path: Path) -> Path:
    from moabb.datasets import BNCI2014_001
    return _extract_bnci_dataset(
        BNCI2014_001(),
        n_eeg_channels=22,
        class_names=["left_hand", "right_hand", "feet", "tongue"],
        cache_path=cache_path,
    )


def build_bci2b_cache(cache_path: Path) -> Path:
    from moabb.datasets import BNCI2014_004
    return _extract_bnci_dataset(
        BNCI2014_004(),
        n_eeg_channels=3,
        class_names=["left_hand", "right_hand"],
        cache_path=cache_path,
    )
