"""GateSteer closed-form step (paper eqs. 7–12).

Omega is never materialized. With the low-rank ridge factors from
``trust_region.py``:

    ||delta||_Omega^2 = ||delta||^2 / lambda - ||D_r^{1/2} U_r^T delta||^2
    Omega v = v / lambda - U_r D_r (U_r^T v)
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

DEFAULT_RANK = 64
DEFAULT_Q = 0.95
DEFAULT_TAU = 1.0
DEFAULT_KP = 1.0
DEFAULT_KI = 0.3
DEFAULT_GAMMA = 0.3
DEFAULT_ETA = 0.1
DEFAULT_ALPHA_MAX = 8.0


def unit_normalize(vector: torch.Tensor) -> torch.Tensor:
    vec = vector.detach().to(dtype=torch.float32).reshape(-1)
    norm = torch.linalg.vector_norm(vec)
    if float(norm.item()) < 1e-12:
        raise ValueError("GateSteer direction has near-zero norm")
    return vec / norm


def omega_apply(vector: torch.Tensor, U: torch.Tensor, D: torch.Tensor, lam: float) -> torch.Tensor:
    """Apply Omega to a vector or to rows of a matrix without forming Omega."""
    if lam <= 0:
        raise ValueError(f"lambda must be positive, got {lam}")
    vec = vector.to(dtype=torch.float32)
    U32 = U.to(dtype=torch.float32, device=vec.device)
    D32 = D.to(dtype=torch.float32, device=vec.device)
    if vec.ndim == 1:
        proj = U32.transpose(0, 1) @ vec
        return vec / lam - U32 @ (D32 * proj)
    proj = vec @ U32
    return vec / lam - (proj * D32) @ U32.transpose(0, 1)


def omega_quadratic(delta: torch.Tensor, U: torch.Tensor, D: torch.Tensor, lam: float) -> torch.Tensor:
    """Squared Mahalanobis distance of ``delta`` (already centered)."""
    if lam <= 0:
        raise ValueError(f"lambda must be positive, got {lam}")
    delta32 = delta.to(dtype=torch.float32)
    U32 = U.to(dtype=torch.float32, device=delta32.device)
    D32 = D.to(dtype=torch.float32, device=delta32.device)
    if delta32.ndim == 1:
        proj = U32.transpose(0, 1) @ delta32
        sq = delta32.pow(2).sum() / lam - (proj.pow(2) * D32).sum()
        return sq.clamp(min=0)
    proj = delta32 @ U32
    sq = delta32.pow(2).sum(dim=-1) / lam - (proj.pow(2) * D32).sum(dim=-1)
    return sq.clamp(min=0)


def alpha_safe(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, radius: float) -> torch.Tensor:
    """Closed-form trust-region upper bound, paper eq. (7)."""
    a_safe = a.clamp(min=1e-12)
    r2 = float(radius) ** 2
    inside = c <= r2
    disc = (b.pow(2) - a_safe * (c - r2)).clamp(min=0)
    inside_step = (-b + disc.sqrt()) / a_safe
    outside_step = torch.clamp(-b / a_safe, min=0)
    return torch.where(inside, inside_step, outside_step).clamp(min=0)


def closed_form_step(
    hidden: torch.Tensor,
    direction: torch.Tensor,
    z_star: float,
    integral: float,
    *,
    mu: torch.Tensor,
    U: torch.Tensor,
    D: torch.Tensor,
    lam: float,
    radius: float,
    omega_v: torch.Tensor,
    a: torch.Tensor,
    k_p: float,
    k_i: float,
    gamma: float,
    eta: float,
    alpha_max: float,
) -> tuple[torch.Tensor, float, dict]:
    """One GateSteer update on a single residual ``hidden`` of shape ``[d]``."""
    h = hidden.to(dtype=torch.float32)
    v = direction.to(dtype=torch.float32, device=h.device)
    mu32 = mu.to(dtype=torch.float32, device=h.device)
    u = omega_v.to(dtype=torch.float32, device=h.device)

    proj = torch.dot(v, h)
    error = float(z_star) - float(proj.item())
    next_integral = (1.0 - float(gamma)) * float(integral) + float(gamma) * error
    alpha_des = max(0.0, float(k_p) * error + float(k_i) * next_integral)

    delta = h - mu32
    b = torch.dot(delta, u)
    c = omega_quadratic(delta, U, D, lam)
    safe = alpha_safe(a.to(device=h.device), b, c, radius)
    alpha = min(alpha_des / (1.0 + float(eta)), float(safe.item()), float(alpha_max))
    alpha = max(0.0, alpha)
    steered = h + alpha * v
    info = {
        "proj": float(proj.item()),
        "error": error,
        "integral": next_integral,
        "alpha_des": alpha_des,
        "alpha_safe": float(safe.item()),
        "alpha": alpha,
        "c": float(c.item()),
        "b": float(b.item()),
    }
    return steered, next_integral, info


def slice_trust_region(payload: dict, rank: int = DEFAULT_RANK, quantile: float = DEFAULT_Q) -> dict:
    """Slice stored ``U_r``, ``D_r`` to ``rank`` and read ``R`` at ``quantile``."""
    U = payload["U_r"].detach().to(dtype=torch.float32)
    D = payload["D_r"].detach().to(dtype=torch.float32).reshape(-1)
    use_rank = int(min(rank, U.shape[1], D.shape[0]))
    if use_rank < 1:
        raise ValueError(f"trust region rank collapsed to {use_rank}")
    U = U[:, :use_rank].contiguous()
    D = D[:use_rank].contiguous()
    qkey = f"{float(quantile):.2f}"
    by_rank = payload.get("quantiles_by_rank") or {}
    rank_map = by_rank.get(str(use_rank)) or by_rank.get(use_rank) or {}
    if qkey in rank_map:
        radius = float(rank_map[qkey])
    elif qkey in (payload.get("quantiles") or {}):
        radius = float(payload["quantiles"][qkey])
    else:
        radius = float(payload["R"])
    if radius <= 0:
        raise ValueError(f"trust region radius must be positive, got {radius}")
    return {
        "mu": payload["mu"].detach().to(dtype=torch.float32).reshape(-1),
        "U": U,
        "D": D,
        "lambda": float(payload["lambda"]),
        "R": radius,
        "rank": use_rank,
        "quantile": float(quantile),
    }


def resolve_trust_region_path(model_name_or_path: str, layer: int, explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
        raise FileNotFoundError(
            f"GateSteer trust region not found at {path}. "
            "Run examples/precompute_trust_region.py first."
        )

    model_name = Path(str(model_name_or_path)).name
    filename = f"trust_region_layer_{int(layer)}.pt"
    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    candidates = [
        Path.cwd() / "vectors" / model_name / filename,
        Path.cwd().parent / "vectors" / model_name / filename,
        repo_root / "vectors" / model_name / filename,
        repo_root / "examples" / "vectors" / model_name / filename,
    ]
    seen = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.append(resolved)
        if resolved.is_file():
            return resolved
    expected = repo_root / "vectors" / model_name / filename
    raise FileNotFoundError(
        f"GateSteer trust region not found at {expected}. "
        "Run examples/precompute_trust_region.py first."
    )


def load_trust_region(
    model_name_or_path: str,
    layer: int,
    rank: int = DEFAULT_RANK,
    quantile: float = DEFAULT_Q,
    explicit: str | None = None,
) -> dict:
    path = resolve_trust_region_path(model_name_or_path, layer, explicit=explicit)
    payload = torch.load(path, map_location="cpu")
    sliced = slice_trust_region(payload, rank=rank, quantile=quantile)
    sliced["path"] = str(path)
    return sliced


class GateSteerController:
    """Per-layer decode controller. ``s_t`` is reset at the start of each sequence."""

    def __init__(
        self,
        direction: torch.Tensor,
        z_star: float,
        trust_region: dict,
        k_p: float = DEFAULT_KP,
        k_i: float = DEFAULT_KI,
        gamma: float = DEFAULT_GAMMA,
        eta: float = DEFAULT_ETA,
        alpha_max: float = DEFAULT_ALPHA_MAX,
    ):
        self.v = unit_normalize(direction)
        self.z_star = float(z_star)
        self.mu = trust_region["mu"].to(dtype=torch.float32).reshape(-1)
        self.U = trust_region["U"].to(dtype=torch.float32)
        self.D = trust_region["D"].to(dtype=torch.float32).reshape(-1)
        self.lam = float(trust_region["lambda"])
        self.radius = float(trust_region["R"])
        self.k_p = float(k_p)
        self.k_i = float(k_i)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.alpha_max = float(alpha_max)
        self.omega_v = omega_apply(self.v, self.U, self.D, self.lam)
        self.a = omega_quadratic(self.v, self.U, self.D, self.lam).clamp(min=1e-12)
        self.integral = 0.0
        self.last_info = None

    def to(self, device) -> "GateSteerController":
        self.v = self.v.to(device=device)
        self.mu = self.mu.to(device=device)
        self.U = self.U.to(device=device)
        self.D = self.D.to(device=device)
        self.omega_v = self.omega_v.to(device=device)
        self.a = self.a.to(device=device)
        return self

    def reset_state(self) -> None:
        self.integral = 0.0
        self.last_info = None

    def step_vector(self, hidden: torch.Tensor) -> torch.Tensor:
        steered, self.integral, self.last_info = closed_form_step(
            hidden,
            self.v,
            self.z_star,
            self.integral,
            mu=self.mu,
            U=self.U,
            D=self.D,
            lam=self.lam,
            radius=self.radius,
            omega_v=self.omega_v,
            a=self.a,
            k_p=self.k_p,
            k_i=self.k_i,
            gamma=self.gamma,
            eta=self.eta,
            alpha_max=self.alpha_max,
        )
        return steered.to(dtype=hidden.dtype)

    def apply(self, hidden: torch.Tensor) -> torch.Tensor:
        """Steer the residual that produces the next token.

        Prefill (sequence length > 1) resets ``s_t`` and edits only the last
        position. Decode steps edit the current length-1 residual.
        """
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(0)
            squeeze = True
        elif hidden.ndim == 3:
            squeeze = False
        else:
            raise ValueError(f"GateSteer hidden must be [T, d] or [B, T, d], got {tuple(hidden.shape)}")

        out = hidden.clone()
        seq_len = out.shape[1]
        if seq_len > 1:
            self.reset_state()
            pos = seq_len - 1
        else:
            pos = 0

        for batch_idx in range(out.shape[0]):
            if batch_idx > 0:
                # SteerEval generates one sequence at a time; keep a single s_t.
                self.reset_state()
            steered = self.step_vector(out[batch_idx, pos])
            out[batch_idx, pos] = steered
        return out.squeeze(0) if squeeze else out


def self_check() -> None:
    """Synthetic residuals: in-ellipsoid step stays feasible; outward overflow yields 0."""
    torch.manual_seed(0)
    hidden_dim = 16
    direction = torch.zeros(hidden_dim)
    direction[0] = 1.0
    direction = unit_normalize(direction)
    trust = {
        "mu": torch.zeros(hidden_dim),
        "U": torch.zeros(hidden_dim, 0),
        "D": torch.zeros(0),
        "lambda": 1.0,
        "R": 1.0,
    }
    controller = GateSteerController(
        direction,
        z_star=10.0,
        trust_region=trust,
        k_p=1.0,
        k_i=0.0,
        gamma=0.3,
        eta=0.0,
        alpha_max=8.0,
    )

    inside = 0.5 * direction
    _, _, info_inside = closed_form_step(
        inside,
        controller.v,
        controller.z_star,
        0.0,
        mu=controller.mu,
        U=controller.U,
        D=controller.D,
        lam=controller.lam,
        radius=controller.radius,
        omega_v=controller.omega_v,
        a=controller.a,
        k_p=controller.k_p,
        k_i=controller.k_i,
        gamma=controller.gamma,
        eta=controller.eta,
        alpha_max=controller.alpha_max,
    )
    if info_inside["alpha"] - info_inside["alpha_safe"] > 1e-5:
        raise AssertionError(
            f"in-ellipsoid step {info_inside['alpha']} exceeded alpha_safe {info_inside['alpha_safe']}"
        )
    steered_inside = inside + info_inside["alpha"] * controller.v
    dist_inside = float(omega_quadratic(steered_inside, controller.U, controller.D, controller.lam).sqrt().item())
    if dist_inside - controller.radius > 1e-4:
        raise AssertionError(f"in-ellipsoid update left the trust region: {dist_inside} > {controller.radius}")

    outside = 2.0 * direction
    _, _, info_outside = closed_form_step(
        outside,
        controller.v,
        controller.z_star,
        0.0,
        mu=controller.mu,
        U=controller.U,
        D=controller.D,
        lam=controller.lam,
        radius=controller.radius,
        omega_v=controller.omega_v,
        a=controller.a,
        k_p=controller.k_p,
        k_i=controller.k_i,
        gamma=controller.gamma,
        eta=controller.eta,
        alpha_max=controller.alpha_max,
    )
    if info_outside["b"] < 0:
        raise AssertionError("outside test residual should move away from the ellipsoid along v")
    if abs(info_outside["alpha"]) > 1e-6:
        raise AssertionError(f"already-outside outward step must be 0, got {info_outside['alpha']}")

    # Low-rank factors: closed form must still keep an interior point feasible.
    factors = torch.randn(hidden_dim, 4)
    cov = factors @ factors.transpose(0, 1) + 0.2 * torch.eye(hidden_dim)
    residuals = torch.distributions.MultivariateNormal(torch.zeros(hidden_dim), covariance_matrix=cov).sample((64,))
    try:
        from steer.utils.trust_region import fit_trust_region
    except TypeError:
        import importlib.util

        trust_path = Path(__file__).resolve().with_name("trust_region.py")
        spec = importlib.util.spec_from_file_location("trust_region_standalone", trust_path)
        trust_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trust_mod)
        fit_trust_region = trust_mod.fit_trust_region

    fitted = fit_trust_region(residuals, rank=4, default_rank=4, slice_ranks=(4,))
    sliced = slice_trust_region(fitted, rank=4, quantile=0.95)
    v = unit_normalize(torch.randn(hidden_dim))
    omega_v = omega_apply(v, sliced["U"], sliced["D"], sliced["lambda"])
    a = omega_quadratic(v, sliced["U"], sliced["D"], sliced["lambda"]).clamp(min=1e-12)
    interior = sliced["mu"] + 0.05 * v
    _, _, info_lr = closed_form_step(
        interior,
        v,
        z_star=1e3,
        integral=0.0,
        mu=sliced["mu"],
        U=sliced["U"],
        D=sliced["D"],
        lam=sliced["lambda"],
        radius=sliced["R"],
        omega_v=omega_v,
        a=a,
        k_p=1.0,
        k_i=0.0,
        gamma=0.3,
        eta=0.0,
        alpha_max=8.0,
    )
    if info_lr["alpha"] - info_lr["alpha_safe"] > 1e-4:
        raise AssertionError("low-rank in-ellipsoid step exceeded alpha_safe")
    print(
        "gate_steer self_check ok "
        f"(inside alpha={info_inside['alpha']:.4f} safe={info_inside['alpha_safe']:.4f}, "
        f"outside alpha={info_outside['alpha']:.4f})"
    )


if __name__ == "__main__":
    self_check()
