"""Neural CDE forecaster for the t-PatchGNN benchmark API (closes the one
runnable documented exception of the E1 table; ContiFormer stays excluded).

Standard Neural CDE recipe (Kidger et al., 2020) adapted to the benchmark's
batch format:
  - Build a continuous control path X(t) from the padded (B,L,D) observations:
    channels = [t, values filled by observation-carry, observation mask]; cubic
    natural spline coefficients via torchcde.
  - Latent z(t) follows dz = f_theta(z) dX(t), solved over the observed window.
  - For each prediction time, evolve to that time and decode all D variables
    with a linear head.

Implements `.forecasting(tp_to_predict, observed_data, observed_tp,
observed_mask) -> (B, Lp, D)` so lib.evaluation runs unmodified.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torchcde


class CDEFunc(nn.Module):
    def __init__(self, hidden: int, in_ch: int, width: int = 128):
        super().__init__()
        self.in_ch = in_ch
        self.net = nn.Sequential(
            nn.Linear(hidden, width), nn.ReLU(),
            nn.Linear(width, hidden * in_ch), nn.Tanh())
        self.hidden = hidden

    def forward(self, t, z):
        return self.net(z).view(*z.shape[:-1], self.hidden, self.in_ch)


class NCDEForecaster(nn.Module):
    def __init__(self, n_vars: int, hidden: int = 64, width: int = 128,
                 solver: str = "rk4", step_frac: float = 0.05):
        super().__init__()
        self.n_vars = n_vars
        self.in_ch = 1 + 2 * n_vars               # time + values + mask
        self.embed = nn.Linear(self.in_ch, hidden)
        self.func = CDEFunc(hidden, self.in_ch, width)
        self.head = nn.Linear(hidden, n_vars)
        self.solver, self.step_frac = solver, step_frac

    def _path(self, od, otp, om):
        """Fill unobserved entries by carry-forward (0 before first obs)."""
        B, L, D = od.shape
        vals = od.clone()
        filled = torch.zeros(B, 1, D, device=od.device)
        out = []
        for l in range(L):
            m = om[:, l:l+1, :]
            filled = m * vals[:, l:l+1, :] + (1 - m) * filled
            out.append(filled)
        v = torch.cat(out, dim=1)
        x = torch.cat([otp.unsqueeze(-1), v, om], dim=-1)          # (B,L,in_ch)
        return torchcde.natural_cubic_coeffs(x, t=None)

    def forecasting(self, tp_to_predict, observed_data, observed_tp, observed_mask):
        B, Lp = tp_to_predict.shape
        coeffs = self._path(observed_data, observed_tp, observed_mask)
        X = torchcde.CubicSpline(coeffs)
        t0, t1 = X.interval
        z0 = self.embed(X.evaluate(t0))
        # union time grid: end of observation window, then each (sorted) query time
        # mapped into the spline's parameterisation. The spline is indexed by
        # position 0..L-1; queries lie beyond the observed window, so we evolve to
        # t1 and continue with a constant-velocity extrapolated control. torchcde
        # CubicSpline extrapolates linearly outside its interval, which suffices.
        t_end = t1
        z1 = torchcde.cdeint(X=X, func=self.func, z0=z0,
                             t=torch.stack([t0, t_end]),
                             method=self.solver,
                             options={"step_size": float((t_end - t0) * self.step_frac)})[:, -1]
        # Evolve beyond the window query-by-query along the extrapolated path.
        # Sort queries; evolve incrementally to save solver calls.
        tq, order = torch.sort(tp_to_predict, dim=1)
        # Map physical query times into spline parameter: the spline's parameter
        # equals index position; observed_tp is stored as a channel, so we
        # approximate the parameter of a future time by linear extension of the
        # last inter-observation spacing. Simpler and standard: evolve in the
        # spline parameter domain proportionally to (t_q - t_last)/mean_dt.
        # mean_dt from the last valid observations:
        last_t = observed_tp.max(dim=1).values                      # (B,)
        span = (last_t - observed_tp.min(dim=1).values).clamp_min(1e-3)
        L = observed_tp.shape[1]
        rate = (L - 1) / span                                       # param units per time unit
        preds = torch.zeros(B, Lp, self.n_vars, device=observed_data.device)
        z = z1
        prev_param = torch.full((B,), float(t_end), device=observed_data.device)
        for j in range(Lp):
            target_param = float(t_end) + ((tq[:, j] - last_t).clamp_min(0) * rate)
            # single shared step: use batch max to keep one solver call, then decode
            # per-sample at its own parameter via linear interp of z between steps.
            step = (target_param - prev_param).clamp_min(0)
            # advance with explicit Euler on the extrapolated control derivative
            # (outside the data window the spline derivative is constant):
            dXdt = X.derivative(torch.tensor(float(t_end), device=z.device))  # (B,in_ch)
            n_sub = 4
            for _ in range(n_sub):
                dz = torch.einsum('bhc,bc->bh', self.func(None, z), dXdt)
                z = z + dz * (step / n_sub).unsqueeze(-1)
            prev_param = target_param
            preds[:, j] = self.head(z)
        # un-sort back to original query order
        inv = torch.argsort(order, dim=1)
        preds = torch.gather(preds, 1, inv.unsqueeze(-1).expand(-1, -1, self.n_vars))
        return preds
