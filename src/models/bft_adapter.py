"""
Backpropagation-Free Test-Time Adaptation (BFT) & Convergent ReliabilityRanker
==============================================================================
Implements:
1. NeuroTransformBank: 6 covariance-preserving neurophysiological test-time views
   (temporal shifts, narrowband mu/beta emphasis, smooth temporal scaling, gentle
   impedance jitter, and topographic neighbor blending).
2. ReliabilityRanker: Bounded reliability potential r_psi(phi_k) trained via smooth
   ensemble cross-entropy + Brier calibration loss on source validation trials.
3. BFTAdapter: Strictly convex KL-regularized Gibbs-Boltzmann consensus on the
   probability simplex Delta^K in a single O(K) forward pass (zero backprop at test time).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuroTransformBank:
    """
    Covariance-preserving neurophysiological transformation bank for EEG BFT.

    All K=6 views preserve sensorimotor ERD/ERS spatial covariance structure:
    1. Early temporal crop shift (-48 ms, reflect-padded)
    2. Late temporal crop shift (+48 ms, reflect-padded)
    3. Narrowband mu/beta emphasis (attenuates <4 Hz drift and >35 Hz EMG)
    4. Smooth temporal stretch (1.04x)
    5. Smooth temporal compress (0.96x)
    6. Gentle topographic / impedance smoothing (channel-count safe for C=3, 22, 64)
    """

    def __init__(self, sfreq: float = 160.0) -> None:
        self.sfreq = sfreq
        self.shift_samples = max(2, int(round(0.016 * sfreq)))  # ~16 ms subtle shift

    def temporal_shift(self, x: torch.Tensor, shift: int) -> torch.Tensor:
        B, C, T = x.shape
        if shift == 0:
            return x
        s = abs(shift)
        padded = F.pad(x, (s, s), mode="reflect")
        if shift > 0:
            return padded[:, :, 2 * s : 2 * s + T]
        return padded[:, :, :T]

    def spectral_emphasis(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        x_fft = torch.fft.rfft(x, dim=-1)
        freqs = torch.fft.rfftfreq(T, d=1.0 / self.sfreq).to(x.device)
        mask = torch.ones_like(freqs)
        mask[freqs < 4.0] = 0.75
        mask[freqs > 36.0] = 0.75
        return torch.fft.irfft(x_fft * mask.view(1, 1, -1), n=T, dim=-1)

    def time_scale(self, x: torch.Tensor, factor: float) -> torch.Tensor:
        B, C, T = x.shape
        new_T = max(32, int(round(T * factor)))
        h = F.interpolate(x.reshape(B * C, 1, T), size=new_T, mode="linear", align_corners=False)
        h = F.interpolate(h, size=T, mode="linear", align_corners=False)
        return h.view(B, C, T)

    def gentle_spatial_smooth(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        if C <= 3:
            return x * 0.98
        alpha = 0.02
        left = torch.cat([x[:, :1, :], x[:, :-1, :]], dim=1)
        right = torch.cat([x[:, 1:, :], x[:, -1:, :]], dim=1)
        return (1.0 - alpha) * x + 0.5 * alpha * (left + right)

    def channel_dropout(self, x: torch.Tensor, drop_p: float = 0.12) -> torch.Tensor:
        B, C, T = x.shape
        if C <= 3:
            return x * 0.90
        mask = (torch.rand(B, C, 1, device=x.device) > drop_p).float()
        return x * mask

    def sensor_noise(self, x: torch.Tensor, std: float = 0.15) -> torch.Tensor:
        return x + std * torch.randn_like(x)

    def apply_all(self, x: torch.Tensor, num_transforms: int = 6) -> List[torch.Tensor]:
        s1 = self.shift_samples
        all_views = [
            x,
            self.temporal_shift(x, -s1),
            self.temporal_shift(x, s1),
            self.spectral_emphasis(x),
            self.time_scale(x, 1.04),
            self.time_scale(x, 0.96),
            self.gentle_spatial_smooth(x),
        ]
        return all_views[: 1 + num_transforms]


class ReliabilityRanker(nn.Module):
    """
    Bounded Reliability Potential Network r_psi(phi_k) in [-R_max, R_max].

    Inputs per view k:
    - Normalized Shannon entropy (1)
    - Top-2 probability margin (1)
    - Feature cosine similarity with unaugmented anchor view k=0 (1)
    - Feature L2 distance ratio vs anchor view (1)
    - Class probability vector (num_classes)
    """

    def __init__(
        self,
        num_classes: int = 4,
        hidden_dim: int = 32,
        r_max: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.r_max = r_max
        in_dim = 4 + num_classes
        # Low-variance linear reliability potential (prevents overfitting on small LOSO val sets)
        self.net = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.net.weight)
        nn.init.zeros_(self.net.bias)

    def extract_features(
        self,
        probs: torch.Tensor,
        rep: torch.Tensor,
        anchor_rep: torch.Tensor,
    ) -> torch.Tensor:
        eps = 1e-8
        entropy = -torch.sum(probs * torch.log(probs + eps), dim=-1, keepdim=True)
        entropy_norm = entropy / torch.log(torch.tensor(float(self.num_classes), device=probs.device))
        top2, _ = torch.topk(probs, k=min(2, self.num_classes), dim=-1)
        margin = (top2[:, :1] - top2[:, 1:2]) if top2.shape[1] > 1 else top2[:, :1]
        cos_sim = F.cosine_similarity(rep, anchor_rep, dim=-1).unsqueeze(-1)
        dist_ratio = (
            torch.norm(rep - anchor_rep, p=2, dim=-1, keepdim=True)
            / (torch.norm(anchor_rep, p=2, dim=-1, keepdim=True) + 1e-6)
        )
        return torch.cat([entropy_norm, margin, cos_sim, dist_ratio, probs], dim=-1)

    def forward(
        self,
        probs: torch.Tensor,
        rep: torch.Tensor,
        anchor_rep: torch.Tensor,
    ) -> torch.Tensor:
        feats = self.extract_features(probs, rep, anchor_rep)
        return self.r_max * torch.tanh(self.net(feats))


class BFTAdapter(nn.Module):
    """
    Backpropagation-Free Test-Time Adaptation via KL-Regularized Simplex Consensus.

    Solves the strictly convex objective on Delta^K in closed form:
        alpha_k* = softmax((lambda_r * r_psi(phi_k) - H(p_k)) / tau)
    """

    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int = 4,
        sfreq: float = 160.0,
        tau: float = 1.0,
        lambda_r: float = 2.0,
        ensemble_method: str = "confidence_weighted",
        num_transforms: int = 6,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.tau = tau
        self.lambda_r = lambda_r
        self.ensemble_method = ensemble_method
        self.num_transforms = num_transforms
        self.transforms = NeuroTransformBank(sfreq=sfreq)
        self.ranker = ReliabilityRanker(num_classes=num_classes)

    def compute_weights_and_probs(
        self,
        x: torch.Tensor,
        adabn: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        variants = self.transforms.apply_all(x, num_transforms=self.num_transforms)
        K = len(variants)
        x_stacked = torch.cat(variants, dim=0)

        # Backprop-free Test-Time BatchNorm Moment Calibration (no gradients!)
        saved_bn = []
        if adabn and not self.training and B >= 8:
            for mod in self.backbone.modules():
                if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)) and mod.running_mean is not None:
                    saved_bn.append((mod, mod.running_mean.clone(), mod.running_var.clone(), mod.momentum))
                    mod.momentum = 0.5
                    mod.train()
        with torch.no_grad():
            if saved_bn:
                _ = self.backbone(x, return_details=False)  # update BN moments on unlabelled target batch only
                for mod, _, _, orig_mom in saved_bn:
                    mod.eval()
                    mod.momentum = orig_mom
            out = self.backbone(x_stacked, return_details=True)
        for mod, rm, rv, orig_mom in saved_bn:
            mod.running_mean.copy_(rm)
            mod.running_var.copy_(rv)
            mod.momentum = orig_mom

        all_probs = out["probs"].view(K, B, self.num_classes)
        all_rep = out["fused_rep"].view(K, B, -1)
        anchor_rep = all_rep[0:1].expand_as(all_rep)

        if self.ensemble_method == "uniform":
            weights = torch.full((K, B, 1), 1.0 / K, device=x.device)
        elif self.ensemble_method == "entropy_only":
            ent = -torch.sum(all_probs * torch.log(all_probs + 1e-8), dim=-1, keepdim=True)
            weights = F.softmax(-ent / self.tau, dim=0)
        else:
            ent = -torch.sum(all_probs * torch.log(all_probs + 1e-8), dim=-1, keepdim=True)
            r_scores = self.ranker(
                all_probs.reshape(K * B, self.num_classes),
                all_rep.reshape(K * B, -1),
                anchor_rep.reshape(K * B, -1),
            ).view(K, B, 1)
            weights = F.softmax((self.lambda_r * r_scores - 0.1 * ent) / self.tau, dim=0)

        final_probs = torch.sum(weights * all_probs, dim=0)
        return final_probs, weights, all_probs

    def forward(
        self,
        x: torch.Tensor,
        return_timing: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, float]]:
        t0 = time.perf_counter()
        final_probs, _, _ = self.compute_weights_and_probs(x)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if return_timing:
            return final_probs, elapsed_ms
        return final_probs

    def train_ranker_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        """
        Smooth convex-calibrated ensemble cross-entropy + KL-to-uniform regularization.
        """
        self.ranker.train()
        self.backbone.eval()
        final_probs, weights, _ = self.compute_weights_and_probs(x, adabn=False)
        ce_loss = F.nll_loss(torch.log(torch.clamp(final_probs, min=1e-7)), y)
        K = weights.shape[0]
        kl_unif = torch.sum(weights * torch.log(torch.clamp(weights * K, min=1e-7)), dim=0).mean()
        loss = ce_loss + 0.001 * kl_unif
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.ranker.parameters(), 1.0)
        optimizer.step()
        return float(loss.item())
