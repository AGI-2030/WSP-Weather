"""Numerically stable log-domain Sinkhorn optimal transport divergence in pure PyTorch.

Implements debiased entropic optimal transport (Sinkhorn divergence) with:
- Automatic float64 upcasting inside log-sum-exp iterations for numerical stability
- Exact first-order gradients via the Envelope / Danskin theorem (O(1) backward memory)
- FIFO feature queues (global and seasonal) for empirical distribution estimation
"""

from __future__ import annotations

from typing import Dict

import torch


_MONTH_TO_SEASON: Dict[int, str] = {
    12: "DJF",
    1: "DJF",
    2: "DJF",
    3: "MAM",
    4: "MAM",
    5: "MAM",
    6: "JJA",
    7: "JJA",
    8: "JJA",
    9: "SON",
    10: "SON",
    11: "SON",
}

SEASONS = ("DJF", "MAM", "JJA", "SON")


def _squared_euclidean_cost(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute pairwise half-squared Euclidean cost matrix C_ij = 0.5 * ||x_i - y_j||_2^2.

    Uses explicit difference rather than ||x||^2 + ||y||^2 - 2<x,y> to avoid
    catastrophic cancellation and ensure exact gradients even when x_i == y_j.
    """
    diff = x[:, None, :] - y[None, :, :]
    return 0.5 * (diff * diff).sum(dim=-1)


def _sinkhorn_ot_cross(
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    n_iters: int,
    anderson_m: int = 12,
) -> torch.Tensor:
    """Compute entropic OT_eps(x, y) with uniform weights in float64.

    Uses safeguarded Anderson-accelerated log-domain Sinkhorn-Knopp iterations
    under ``torch.no_grad()`` to solve for the dual potentials (f*, g*) to high
    accuracy even at small regularization, then attaches exact first-order
    gradients to ``x`` and ``y`` via the Envelope / Danskin theorem:
        grad_C OT_eps(x, y) = pi*
    """
    n, m = x.shape[0], y.shape[0]
    device = x.device

    cost = _squared_euclidean_cost(x, y)
    c_det = cost.detach()
    if not torch.isfinite(c_det).all():
        nan_val = torch.full((), float("nan"), dtype=cost.dtype, device=device)
        return nan_val + 0.0 * cost.sum()

    with torch.no_grad():
        log_a = torch.full(
            (n,),
            -torch.log(torch.tensor(float(n), dtype=torch.float64, device=device)),
            dtype=torch.float64,
            device=device,
        )
        log_b = torch.full(
            (m,),
            -torch.log(torch.tensor(float(m), dtype=torch.float64, device=device)),
            dtype=torch.float64,
            device=device,
        )

        f = torch.zeros(n, dtype=torch.float64, device=device)
        inv_eps = 1.0 / eps

        g = -eps * torch.logsumexp(log_a[:, None] + (f[:, None] - c_det) * inv_eps, dim=-2)

        hist_x: list[torch.Tensor] = []
        hist_r: list[torch.Tensor] = []

        for it in range(n_iters):
            f_next = -eps * torch.logsumexp(log_b[None, :] + (g[None, :] - c_det) * inv_eps, dim=-1)
            g_next = -eps * torch.logsumexp(log_a[:, None] + (f_next[:, None] - c_det) * inv_eps, dim=-2)

            if anderson_m > 1 and it >= 1:
                r = f_next - f
                hist_x.append(f)
                hist_r.append(r)
                if len(hist_x) > anderson_m:
                    hist_x.pop(0)
                    hist_r.pop(0)

                k = len(hist_x)
                if k >= 2:
                    d_r = torch.stack([hist_r[i + 1] - hist_r[i] for i in range(k - 1)], dim=1)
                    d_x = torch.stack([hist_x[i + 1] - hist_x[i] for i in range(k - 1)], dim=1)
                    if torch.isfinite(d_r).all() and torch.isfinite(hist_r[-1]).all():
                        m_dim = k - 1
                        gram = d_r.T @ d_r
                        reg = 1e-14 * (gram.diagonal().sum() / float(m_dim)) + 1e-30
                        eye = torch.eye(m_dim, dtype=torch.float64, device=device)
                        rhs = d_r.T @ hist_r[-1]
                        try:
                            gamma = torch.linalg.solve(gram + reg * eye, rhs)
                            f_cand = f_next - (d_x + d_r) @ gamma
                            g_cand = -eps * torch.logsumexp(
                                log_a[:, None] + (f_cand[:, None] - c_det) * inv_eps, dim=-2
                            )
                            # Monotone dual safeguard: accept Anderson step iff finite and dual >= plain step
                            d_next = f_next.mean() + g_next.mean()
                            d_cand = f_cand.mean() + g_cand.mean()
                            accept = torch.isfinite(d_cand) & (d_cand >= d_next)
                            f = torch.where(accept, f_cand, f_next)
                            g = torch.where(accept, g_cand, g_next)
                        except RuntimeError:
                            f, g = f_next, g_next
                    else:
                        f, g = f_next, g_next
                else:
                    f, g = f_next, g_next
            else:
                f, g = f_next, g_next

        # Primal transport plan pi*_ij = a_i b_j exp((f*_i + g*_j - C_ij) / eps)
        log_pi = log_a[:, None] + log_b[None, :] + (f[:, None] + g[None, :] - c_det) * inv_eps
        pi = torch.exp(log_pi)

        # Exact dual objective value at convergence: <f*, a> + <g*, b>
        dual_val = f.mean() + g.mean()
        # Constant offset so output value equals dual_val while gradient is <pi*, dC>
        offset = dual_val - (pi * c_det).sum()

    return (pi * cost).sum() + offset


def _sinkhorn_ot_self(
    x: torch.Tensor,
    eps: float,
    n_iters: int,
) -> torch.Tensor:
    """Compute symmetric entropic OT_eps(x, x) with uniform weights in float64.

    Uses the damped symmetric log-domain fixed-point iteration
        f <- 0.5 * (f + T(f))
    which converges rapidly without oscillation, and attaches exact first-order
    gradients via the Envelope / Danskin theorem.
    """
    n = x.shape[0]
    device = x.device

    cost = _squared_euclidean_cost(x, x)
    c_det = cost.detach()
    if not torch.isfinite(c_det).all():
        nan_val = torch.full((), float("nan"), dtype=cost.dtype, device=device)
        return nan_val + 0.0 * cost.sum()

    with torch.no_grad():
        log_a = torch.full((n,), -torch.log(torch.tensor(float(n), dtype=torch.float64, device=device)),
                           dtype=torch.float64, device=device)

        f = torch.zeros(n, dtype=torch.float64, device=device)
        inv_eps = 1.0 / eps

        for _ in range(n_iters):
            t_f = -eps * torch.logsumexp(log_a[None, :] + (f[None, :] - c_det) * inv_eps, dim=-1)
            f = 0.5 * (f + t_f)

        # Primal transport plan pi*_ij = a_i a_j exp((f*_i + f*_j - C_ij) / eps)
        log_pi = log_a[:, None] + log_a[None, :] + (f[:, None] + f[None, :] - c_det) * inv_eps
        pi = torch.exp(log_pi)

        # Exact dual objective value at convergence: 2 * <f*, a>
        dual_val = 2.0 * f.mean()
        offset = dual_val - (pi * c_det).sum()

    return (pi * cost).sum() + offset


def sinkhorn_divergence(
    x: torch.Tensor,
    y: torch.Tensor,
    blur: float = 0.5,
    n_iters: int = 50,
) -> torch.Tensor:
    """Compute the debiased Sinkhorn divergence S_eps(x, y) between empirical measures.

    .. math::
        S_\\varepsilon(x, y) = \\mathrm{OT}_\\varepsilon(x, y)
            - \\tfrac{1}{2} \\mathrm{OT}_\\varepsilon(x, x)
            - \\tfrac{1}{2} \\mathrm{OT}_\\varepsilon(y, y)

    with cost :math:`C_{ij} = \\tfrac{1}{2} \\|x_i - y_j\\|_2^2` and entropic
    regularization :math:`\\varepsilon = \\mathrm{blur}^2`.

    Internally upcasts inputs to ``torch.float64`` for log-sum-exp numerical
    stability and returns a scalar tensor in the promoted dtype of ``(x, y)``,
    preserving autograd gradients to ``x`` (and ``y`` if ``y.requires_grad``).

    Args:
        x: Empirical model samples of shape ``[N, D]``.
        y: Empirical reference samples of shape ``[M, D]``.
        blur: Entropic regularization length scale (> 0); ``eps = blur ** 2``.
        n_iters: Number of log-domain Sinkhorn iterations (>= 1).

    Returns:
        Scalar tensor containing :math:`S_\\varepsilon(x, y)`.
    """
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError(f"Expected 2D tensors [N, D] and [M, D], got shapes {tuple(x.shape)} and {tuple(y.shape)}.")
    if x.shape[0] < 1 or y.shape[0] < 1:
        raise ValueError(f"Inputs must be non-empty, got shapes {tuple(x.shape)} and {tuple(y.shape)}.")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"Feature dimensions must match, got {x.shape[1]} and {y.shape[1]}.")
    if blur <= 0.0:
        raise ValueError(f"blur must be positive, got {blur}.")
    if n_iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters}.")

    out_dtype = torch.promote_types(x.dtype, y.dtype)
    eps = float(blur) ** 2

    x64 = x.to(torch.float64)
    y64 = y.to(torch.float64)

    ot_xy = _sinkhorn_ot_cross(x64, y64, eps=eps, n_iters=n_iters)
    ot_xx = _sinkhorn_ot_self(x64, eps=eps, n_iters=n_iters)
    ot_yy = _sinkhorn_ot_self(y64, eps=eps, n_iters=n_iters)

    div = ot_xy - 0.5 * ot_xx - 0.5 * ot_yy
    return div.to(out_dtype)


class FeatureQueue:
    """Fixed-capacity FIFO buffer of detached feature vectors for OT distribution matching."""

    def __init__(self, max_len: int = 64, dim: int = 14) -> None:
        if max_len < 1:
            raise ValueError(f"max_len must be >= 1, got {max_len}.")
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        self.max_len = int(max_len)
        self.dim = int(dim)
        self._buf: torch.Tensor = torch.empty((0, self.dim), dtype=torch.float32)

    def __len__(self) -> int:
        return int(self._buf.shape[0])

    def with_live(self, live: torch.Tensor) -> torch.Tensor:
        """Concatenate live batch with up to ``max_len - B`` detached history rows.

        Args:
            live: Live feature tensor of shape ``[B, D]`` (gradients preserved).

        Returns:
            Tensor of shape ``[min(B + len(self), max_len), D]`` on ``live.device``
            and ``live.dtype``, with gradients flowing only through ``live``.
        """
        if live.ndim != 2 or live.shape[1] != self.dim:
            raise ValueError(f"Expected live tensor of shape [B, {self.dim}], got {tuple(live.shape)}.")

        batch_size = live.shape[0]
        if batch_size >= self.max_len or len(self) == 0:
            return live[: self.max_len]

        n_hist = min(len(self), self.max_len - batch_size)
        hist = self._buf[-n_hist:].detach().to(device=live.device, dtype=live.dtype)
        return torch.cat([live, hist], dim=0)

    def push(self, feats: torch.Tensor) -> None:
        """Detach ``feats``, filter finite rows, and append to the FIFO buffer."""
        if feats.ndim != 2 or feats.shape[1] != self.dim:
            raise ValueError(f"Expected feats tensor of shape [B, {self.dim}], got {tuple(feats.shape)}.")

        detached = feats.detach()
        finite_mask = torch.isfinite(detached).all(dim=-1)
        valid = detached[finite_mask]
        if valid.shape[0] == 0:
            return

        valid = valid.clone()
        if len(self) == 0:
            combined = valid
        else:
            buf = self._buf.to(device=valid.device, dtype=valid.dtype)
            combined = torch.cat([buf, valid], dim=0)

        if combined.shape[0] > self.max_len:
            combined = combined[-self.max_len :]

        self._buf = combined.detach()


class SeasonalFeatureQueue:
    """Manages four seasonal ``FeatureQueue`` instances (DJF, MAM, JJA, SON) keyed by month 1..12."""

    def __init__(self, max_len: int = 64, dim: int = 14) -> None:
        self.max_len = int(max_len)
        self.dim = int(dim)
        self.queues: Dict[str, FeatureQueue] = {
            season: FeatureQueue(max_len=self.max_len, dim=self.dim)
            for season in SEASONS
        }

    @staticmethod
    def season_for_month(month: int) -> str:
        """Map calendar month (1..12) to meteorological season ('DJF', 'MAM', 'JJA', 'SON')."""
        if not isinstance(month, int) or isinstance(month, bool) or month not in _MONTH_TO_SEASON:
            raise ValueError(f"month must be an integer in 1..12, got {month!r}.")
        return _MONTH_TO_SEASON[month]

    def __len__(self) -> int:
        return sum(len(q) for q in self.queues.values())

    def with_live(self, month: int, live: torch.Tensor) -> torch.Tensor:
        """Concatenate ``live`` with detached history from the season corresponding to ``month``."""
        season = self.season_for_month(month)
        return self.queues[season].with_live(live)

    def push(self, month: int, feats: torch.Tensor) -> None:
        """Push ``feats`` into the FIFO queue for the season corresponding to ``month``."""
        season = self.season_for_month(month)
        self.queues[season].push(feats)
