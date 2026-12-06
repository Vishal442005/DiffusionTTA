"""
Riemannian Tangent-Space Resting-State Encoder (Volume-Conduction Coupled)
==========================================================================
Maps 30s passive resting-state EEG (C x T_rest) into a compact subject manifold
embedding z_rest in R^d that captures:
1. Subject-specific cortical volume-conduction covariance on the SPD manifold S_++^C
   via Ledoit-Wolf shrinkage and Riemannian tangent-space alignment around the
   training-cohort Frechet mean Sigma_ref.
2. Multi-band log-power spectral density (delta, theta, alpha/mu, beta, gamma)
   and Individual Alpha Peak Frequency (IAF).

Supports arbitrary montages (C=64 PhysioNet, C=22 BCI IV-2a, C=3 BCI IV-2b).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralFeatureExtractor(nn.Module):
    """Differentiable multi-band log-PSD and Individual Alpha Peak Frequency (IAF) extractor."""

    def __init__(
        self,
        sfreq: float = 160.0,
        n_channels: int = 64,
        bands: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> None:
        super().__init__()
        self.sfreq = sfreq
        self.n_channels = n_channels
        self.bands = bands or {
            "delta": (0.5, 4.0),
            "theta": (4.0, 8.0),
            "alpha": (8.0, 13.0),
            "beta": (13.0, 30.0),
            "gamma": (30.0, 40.0),
        }
        self.num_bands = len(self.bands)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C, T = x.shape
        fft_vals = torch.fft.rfft(x, dim=-1)
        psd = (torch.abs(fft_vals) ** 2) / float(T)
        freqs = torch.fft.rfftfreq(T, d=1.0 / self.sfreq).to(x.device)

        band_powers = []
        for low, high in self.bands.values():
            mask = (freqs >= low) & (freqs < high)
            if mask.sum() > 0:
                p = torch.log(torch.mean(psd[:, :, mask], dim=-1) + 1e-8)
            else:
                p = torch.zeros(B, C, device=x.device)
            band_powers.append(p)

        # Soft IAF estimate in [7.5, 13.5] Hz
        alpha_mask = (freqs >= 7.5) & (freqs <= 13.5)
        if alpha_mask.sum() > 0:
            alpha_psd = psd[:, :, alpha_mask].mean(dim=1)  # (B, F_alpha)
            alpha_freqs = freqs[alpha_mask].unsqueeze(0)
            weights = F.softmax(alpha_psd / (alpha_psd.mean(dim=-1, keepdim=True) + 1e-8), dim=-1)
            iaf = (weights * alpha_freqs).sum(dim=-1, keepdim=True) / 13.5  # normalized ~ [0.55, 1.0]
        else:
            iaf = torch.full((B, 1), 10.0 / 13.5, device=x.device)

        return torch.stack(band_powers, dim=-1), iaf  # (B, C, num_bands), (B, 1)


class RiemannianCovarianceExtractor(nn.Module):
    """
    Computes Ledoit-Wolf shrinkage-regularized SPD spatial covariance matrices
    and projects them to the tangent space of the cohort Frechet mean Sigma_ref.
    """

    def __init__(self, n_channels: int = 64, shrinkage: float = 0.05) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.shrinkage = shrinkage
        self.register_buffer("ref_inv_sqrt", torch.eye(n_channels, dtype=torch.float32))
        self.register_buffer("triu_row", torch.triu_indices(n_channels, n_channels, offset=0)[0])
        self.register_buffer("triu_col", torch.triu_indices(n_channels, n_channels, offset=0)[1])
        self.tangent_dim = n_channels * (n_channels + 1) // 2

    @torch.no_grad()
    def fit_reference_mean(self, X_rest: torch.Tensor) -> None:
        """Fit Log-Euclidean Frechet mean Sigma_ref^(-1/2) on source-cohort resting EEG only."""
        covs = self.compute_spd_cov(X_rest).double()
        eigvals, eigvecs = torch.linalg.eigh(covs)
        eigvals = torch.clamp(eigvals, min=1e-6)
        log_covs = torch.einsum("bij,bj,bkj->bik", eigvecs, torch.log(eigvals), eigvecs)
        mean_log = log_covs.mean(dim=0)
        m_vals, m_vecs = torch.linalg.eigh(mean_log)
        inv_sqrt = m_vecs @ torch.diag(torch.exp(-0.5 * m_vals)) @ m_vecs.T
        self.ref_inv_sqrt.copy_(inv_sqrt.float())

    def compute_spd_cov(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        x_c = x - x.mean(dim=-1, keepdim=True)
        cov = torch.bmm(x_c, x_c.transpose(1, 2)) / float(max(1, T - 1))
        tr = torch.diagonal(cov, dim1=1, dim2=2).sum(-1, keepdim=True).unsqueeze(-1) + 1e-8
        cov_norm = (cov / tr) * float(C)
        eye = torch.eye(C, device=x.device, dtype=x.dtype).unsqueeze(0)
        return (1.0 - self.shrinkage) * cov_norm + self.shrinkage * eye

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cov = self.compute_spd_cov(x)  # (B, C, C)
        ref = self.ref_inv_sqrt.unsqueeze(0)
        whitened = ref @ cov @ ref
        whitened = 0.5 * (whitened + whitened.transpose(1, 2))
        eigvals, eigvecs = torch.linalg.eigh(whitened.float())
        eigvals = torch.clamp(eigvals, min=1e-5)
        logm = torch.einsum("bij,bj,bkj->bik", eigvecs, torch.log(eigvals), eigvecs)
        tangent_vec = logm[:, self.triu_row, self.triu_col]  # (B, C*(C+1)/2)
        return tangent_vec, cov


class RestingStateEncoder(nn.Module):
    """
    Riemannian Tangent-Space + Spectral VAE mapping passive resting EEG into z_rest in R^d.
    """

    def __init__(
        self,
        in_channels: int = 64,
        latent_dim: int = 64,
        sfreq: float = 160.0,
        spatial_hidden_dim: int = 128,
        spectral_hidden_dim: int = 64,
        fusion_hidden_dim: int = 128,
        kl_weight: float = 1e-4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.sfreq = sfreq
        self.kl_weight = float(kl_weight)

        self.spectral_extractor = SpectralFeatureExtractor(sfreq=sfreq, n_channels=in_channels)
        self.riemann_extractor = RiemannianCovarianceExtractor(n_channels=in_channels)
        self.num_bands = self.spectral_extractor.num_bands
        tangent_dim = self.riemann_extractor.tangent_dim

        self.spatial_encoder = nn.Sequential(
            nn.Linear(tangent_dim, spatial_hidden_dim),
            nn.LayerNorm(spatial_hidden_dim),
            nn.GELU(),
            nn.Linear(spatial_hidden_dim, spatial_hidden_dim),
            nn.LayerNorm(spatial_hidden_dim),
            nn.GELU(),
        )

        self.spectral_encoder = nn.Sequential(
            nn.Linear(in_channels * self.num_bands + 1, spectral_hidden_dim),
            nn.LayerNorm(spectral_hidden_dim),
            nn.GELU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(spatial_hidden_dim + spectral_hidden_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(fusion_hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(fusion_hidden_dim, latent_dim)

        # Decoders for self-supervised reconstruction of tangent vector & spectral profile
        self.decoder_fusion = nn.Sequential(
            nn.Linear(latent_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.GELU(),
        )
        self.tangent_decoder = nn.Linear(fusion_hidden_dim, tangent_dim)
        self.spectral_decoder = nn.Linear(fusion_hidden_dim, in_channels * self.num_bands)

    @torch.no_grad()
    def fit_reference(self, X_rest: torch.Tensor) -> None:
        self.riemann_extractor.fit_reference_mean(X_rest)

    def encode(self, x: torch.Tensor, sample: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tangent_vec, _ = self.riemann_extractor(x)
        spec, iaf = self.spectral_extractor(x)
        h_spatial = self.spatial_encoder(tangent_vec)
        h_spectral = self.spectral_encoder(torch.cat([spec.flatten(1), iaf], dim=-1))
        h = self.fusion(torch.cat([h_spatial, h_spectral], dim=-1))
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-8.0, max=8.0)

        if sample or self.training:
            std = torch.exp(0.5 * logvar)
            s = mu + torch.randn_like(std) * std
        else:
            s = mu
        return s, mu, logvar

    def decode(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_dec = self.decoder_fusion(s)
        recon_tangent = self.tangent_decoder(h_dec)
        recon_spec = self.spectral_decoder(h_dec).view(-1, self.in_channels, self.num_bands)
        return recon_tangent, recon_spec

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        tangent_vec, _ = self.riemann_extractor(x)
        spec, _ = self.spectral_extractor(x)
        s, mu, logvar = self.encode(x, sample=self.training)
        recon_tangent, recon_spec = self.decode(s)
        return {
            "s": s,
            "mu": mu,
            "logvar": logvar,
            "target_tangent": tangent_vec,
            "target_spec": spec,
            "recon_tangent": recon_tangent,
            "recon_spec": recon_spec,
        }

    def compute_loss(self, out: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        loss_tan = F.mse_loss(out["recon_tangent"], out["target_tangent"])
        loss_spec = F.mse_loss(out["recon_spec"], out["target_spec"])
        kl = -0.5 * torch.mean(1 + out["logvar"] - out["mu"].pow(2) - out["logvar"].exp())
        total = loss_tan + loss_spec + self.kl_weight * kl
        return {"loss": total, "loss_tangent": loss_tan, "loss_spec": loss_spec, "kl": kl}
