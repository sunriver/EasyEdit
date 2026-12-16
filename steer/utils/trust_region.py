"""Low-rank ridge Mahalanobis trust region (paper eqs. 2–6).

The precision matrix Omega is never materialized. Callers store ``U_r`` and the
Woodbury diagonal ``D_r`` and apply

    ||delta||_Omega^2 = ||delta||^2 / lambda - ||D_r^{1/2} U_r^T delta||^2.
"""

from __future__ import annotations

import torch

DEFAULT_RANK = 64
SLICE_RANKS = (16, 32, 64, 128)
DEFAULT_QUANTILES = (0.85, 0.90, 0.95, 0.99)
DEFAULT_Q = 0.95


def _as_float64(residuals: torch.Tensor) -> torch.Tensor:
    if residuals.ndim != 2:
        raise ValueError(f"residuals must be [num_tokens, hidden], got {tuple(residuals.shape)}")
    if residuals.shape[0] < 2:
        raise ValueError(f"need at least 2 residuals to fit a covariance, got {residuals.shape[0]}")
    return residuals.detach().to(dtype=torch.float64, device="cpu")


def mahalanobis(delta: torch.Tensor, U: torch.Tensor, D: torch.Tensor, lam: float) -> torch.Tensor:
    """Unsquired Mahalanobis distance of each row of ``delta`` (already centered)."""
    if lam <= 0:
        raise ValueError(f"lambda must be positive, got {lam}")
    delta64 = delta.to(dtype=torch.float64)
    proj = delta64 @ U.to(dtype=torch.float64)
    sq = delta64.pow(2).sum(dim=-1) / lam - (proj.pow(2) * D.to(dtype=torch.float64)).sum(dim=-1)
    return sq.clamp(min=0).sqrt()


def _quantiles(distances: torch.Tensor, quantiles: tuple[float, ...]) -> dict[str, float]:
    out = {}
    for q in quantiles:
        out[f"{q:.2f}"] = float(torch.quantile(distances, q).item())
    return out


def fit_trust_region(
    residuals: torch.Tensor,
    rank: int = 128,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    default_rank: int = DEFAULT_RANK,
    slice_ranks: tuple[int, ...] = SLICE_RANKS,
) -> dict:
    """Fit mu, U_r, D_r, lambda and distance quantiles from decode residuals [M, d]."""
    x = _as_float64(residuals)
    num_tokens, hidden = x.shape
    rank = int(min(rank, hidden - 1, num_tokens - 1))
    if rank < 1:
        raise ValueError(f"rank collapsed to {rank} for residuals {tuple(x.shape)}")

    mu = x.mean(dim=0)
    centered = x - mu
    cov = centered.transpose(0, 1).matmul(centered) / num_tokens
    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.clamp(min=0)

    top = slice(hidden - rank, hidden)
    eigenvalues = evals[top].flip(0).contiguous()
    U = evecs[:, top].flip(1).contiguous()

    trace = float(evals.sum().item())
    leftover = trace - float(eigenvalues.sum().item())
    lam = leftover / (hidden - rank)
    floor = 1e-6 * trace / hidden
    lam = max(lam, floor, 1e-12)

    D = eigenvalues / (lam * (eigenvalues + lam))

    use_rank = min(default_rank, rank)
    distances = mahalanobis(centered, U[:, :use_rank], D[:use_rank], lam)
    qmap = _quantiles(distances, quantiles)
    default_key = f"{DEFAULT_Q:.2f}"
    if default_key not in qmap:
        raise ValueError(f"default quantile {DEFAULT_Q} is not in {quantiles}")

    by_rank = {}
    for r in slice_ranks:
        if r > rank:
            continue
        dist_r = mahalanobis(centered, U[:, :r], D[:r], lam)
        by_rank[str(r)] = _quantiles(dist_r, quantiles)

    return {
        "mu": mu.to(dtype=torch.float32),
        "U_r": U.to(dtype=torch.float32),
        "D_r": D.to(dtype=torch.float32),
        "eigenvalues": eigenvalues.to(dtype=torch.float32),
        "lambda": lam,
        "R": qmap[default_key],
        "quantiles": qmap,
        "quantiles_by_rank": by_rank,
        "rank": rank,
        "default_rank": use_rank,
        "num_tokens": num_tokens,
        "hidden": hidden,
    }


def self_check() -> None:
    """CPU check: low-rank distance matches the explicit inverse of Sigma_lambda."""
    torch.manual_seed(0)
    hidden, rank, num_tokens = 24, 6, 80
    factors = torch.randn(hidden, rank, dtype=torch.float64)
    cov_true = factors @ factors.transpose(0, 1) + 0.05 * torch.eye(hidden, dtype=torch.float64)
    dist = torch.distributions.MultivariateNormal(torch.zeros(hidden, dtype=torch.float64), covariance_matrix=cov_true)
    residuals = dist.sample((num_tokens,))

    fitted = fit_trust_region(residuals, rank=rank, default_rank=4, slice_ranks=(2, 4, 6))
    lam = fitted["lambda"]
    U = fitted["U_r"].to(dtype=torch.float64)
    evals = fitted["eigenvalues"].to(dtype=torch.float64)
    sigma = U @ torch.diag(evals) @ U.transpose(0, 1) + lam * torch.eye(hidden, dtype=torch.float64)
    omega = torch.linalg.inv(sigma)

    delta = residuals[:8].to(dtype=torch.float64) - fitted["mu"].to(dtype=torch.float64)
    explicit = torch.sqrt(torch.einsum("ni,ij,nj->n", delta, omega, delta).clamp(min=0))
    approx = mahalanobis(delta, fitted["U_r"], fitted["D_r"], lam)
    err = (explicit - approx).abs().max().item()
    if err > 1e-4:
        raise AssertionError(f"Mahalanobis mismatch {err}")

    for key in ("0.85", "0.90", "0.95", "0.99"):
        if key not in fitted["quantiles"]:
            raise AssertionError(f"missing quantile {key}")
    for r in ("2", "4", "6"):
        if r not in fitted["quantiles_by_rank"] or "0.95" not in fitted["quantiles_by_rank"][r]:
            raise AssertionError(f"missing rank slice {r}")
    if fitted["lambda"] <= 0 or fitted["R"] <= 0:
        raise AssertionError("lambda and R must be positive")
    print(f"trust_region self_check ok (max abs err {err:.3e}, R={fitted['R']:.4f}, lambda={fitted['lambda']:.4e})")
