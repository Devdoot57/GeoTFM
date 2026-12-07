"""
Fast Deterministic ODE Samplers for GeoTDM: DDIM (eta=0) & DPM-Solver++ (2M).
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.nn.pool import global_mean_pool


class GeoTDMFastSampler:
    """DDIM (eta=0) and 2nd-order Multistep DPM-Solver++ (2M, denoise-to-zero) for GeoTDM."""

    def __init__(
        self,
        denoise_network: torch.nn.Module,
        alphas_cumprod: np.ndarray,
        mode: str = "cond",
        rescale_timesteps: bool = False,
    ):
        if mode not in ("cond", "uncond"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.net = denoise_network
        self.mode = mode
        self.rescale_timesteps = rescale_timesteps

        acp = np.clip(np.asarray(alphas_cumprod, dtype=np.float64), 1e-12, 1.0 - 1e-12)
        self.num_timesteps = len(acp)
        self.alphas_cumprod = acp
        self.alphas = np.sqrt(acp)
        self.sigmas = np.sqrt(1.0 - acp)
        self.lambdas = np.log(self.alphas) - np.log(self.sigmas)

    @staticmethod
    def project_to_subspace(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Project [BN, 3, T] onto the zero-CoM subspace X_P."""
        com = global_mean_pool(x.mean(dim=-1), batch)[batch].unsqueeze(-1)
        return x - com

    def _compute_x_ref(self, model_kwargs: Dict) -> Optional[torch.Tensor]:
        if self.mode == "uncond":
            return None
        if getattr(self.net, "learn_ref_frame", False):
            return self.net(diffusion_t=None, x=None, compute_ref=True, **model_kwargs)
        cond_mask = model_kwargs["cond_mask"].view(-1).bool()
        x_cond = model_kwargs["x_given"][..., cond_mask]
        batch = model_kwargs["batch"]
        return global_mean_pool(x_cond.mean(dim=-1), batch)[batch].unsqueeze(-1)

    def _predict_eps(
        self,
        z: torch.Tensor,
        t_idx: int,
        x_ref: Optional[torch.Tensor],
        model_kwargs: Dict,
    ) -> torch.Tensor:
        batch = model_kwargs["batch"]
        t_val = float(t_idx) * (1000.0 / float(self.num_timesteps)) if self.rescale_timesteps else float(t_idx)
        t_tensor = torch.full((z.size(0),), t_val, device=z.device, dtype=z.dtype)

        if self.mode == "cond":
            eps_pred, _ = self.net(diffusion_t=t_tensor, x=x_ref + z, **model_kwargs)
            return eps_pred

        x_in = self.project_to_subspace(z, batch)
        eps_pred, _ = self.net(diffusion_t=t_tensor, x=x_in, **model_kwargs)
        return self.project_to_subspace(eps_pred, batch)

    def _make_ddim_timesteps(self, num_steps: int) -> List[int]:
        """Strictly decreasing integer timesteps [T-1, ..., 0] of length `num_steps`."""
        T = self.num_timesteps
        if not (1 <= num_steps <= T):
            raise ValueError(f"num_steps must be in [1, {T}], got {num_steps}")
        ts = np.round(np.linspace(T - 1, 0, num_steps)).astype(int).tolist()
        for i in range(1, len(ts)):
            if ts[i] >= ts[i - 1]:
                ts[i] = max(0, ts[i - 1] - 1)
        return ts

    def _make_logsnr_timesteps(self, num_intervals: int) -> List[int]:
        """Strictly decreasing log-SNR-uniform grid [T-1, ..., 0] of length `num_intervals + 1`."""
        T = self.num_timesteps
        if not (1 <= num_intervals <= T - 1):
            raise ValueError(f"num_intervals must be in [1, {T - 1}], got {num_intervals}")
        lam_grid = np.linspace(self.lambdas[T - 1], self.lambdas[0], num_intervals + 1)
        ts = [int(np.argmin(np.abs(self.lambdas - lv))) for lv in lam_grid]
        ts[0] = T - 1
        ts[-1] = 0
        for i in range(1, num_intervals):
            ts[i] = max(num_intervals - i, min(ts[i], ts[i - 1] - 1))
        return ts

    @torch.no_grad()
    def sample_ddim(
        self,
        shape: Tuple[int, ...],
        num_steps: int,
        model_kwargs: Dict,
        eta: float = 0.0,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Deterministic DDIM (eta=0) or stochastic DDIM (eta>0). Uses exact `num_steps` NFEs."""
        dev = model_kwargs["x_given"].device
        dtype = model_kwargs["x_given"].dtype
        batch = model_kwargs["batch"]

        x_ref = self._compute_x_ref(model_kwargs)
        z = torch.randn(shape, device=dev, dtype=dtype) if noise is None else noise.to(dev, dtype)
        if self.mode == "uncond":
            z = self.project_to_subspace(z, batch)

        ts = self._make_ddim_timesteps(num_steps)
        for i, t_idx in enumerate(ts):
            eps_pred = self._predict_eps(z, t_idx, x_ref, model_kwargs)
            x0_pred = (z - self.sigmas[t_idx] * eps_pred) / self.alphas[t_idx]

            if i == len(ts) - 1:
                z = x0_pred
            else:
                t_next = ts[i + 1]
                a_next, s_next = self.alphas[t_next], self.sigmas[t_next]
                if eta == 0.0:
                    z = a_next * x0_pred + s_next * eps_pred
                else:
                    acp_t = self.alphas_cumprod[t_idx]
                    acp_next = self.alphas_cumprod[t_next]
                    sigma_eta = eta * math.sqrt(
                        max(0.0, (1.0 - acp_next) / (1.0 - acp_t) * (1.0 - acp_t / acp_next))
                    )
                    dir_coeff = math.sqrt(max(0.0, 1.0 - acp_next - sigma_eta ** 2))
                    eps_rand = torch.randn_like(z)
                    if self.mode == "uncond":
                        eps_rand = self.project_to_subspace(eps_rand, batch)
                    z = a_next * x0_pred + dir_coeff * eps_pred + sigma_eta * eps_rand

            if self.mode == "uncond":
                z = self.project_to_subspace(z, batch)

        return (x_ref + z) if self.mode == "cond" else z

    @torch.no_grad()
    def sample_dpmpp_2m(
        self,
        shape: Tuple[int, ...],
        num_steps: int,
        model_kwargs: Dict,
        lower_order_final: bool = True,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        2nd-Order Multistep DPM-Solver++ (2M) in data-prediction form with
        uniform log-SNR spacing and a final denoise-to-zero pass at t=0.
        Uses exact `num_steps` NFEs (1 NFE/step).
        """
        dev = model_kwargs["x_given"].device
        dtype = model_kwargs["x_given"].dtype
        batch = model_kwargs["batch"]

        x_ref = self._compute_x_ref(model_kwargs)
        z = torch.randn(shape, device=dev, dtype=dtype) if noise is None else noise.to(dev, dtype)
        if self.mode == "uncond":
            z = self.project_to_subspace(z, batch)

        ts = self._make_logsnr_timesteps(num_steps - 1)
        x0_prev = None
        h_prev = None

        for i in range(num_steps):
            t_cur = ts[i]
            eps_pred = self._predict_eps(z, t_cur, x_ref, model_kwargs)
            a_cur, s_cur = self.alphas[t_cur], self.sigmas[t_cur]
            x0_cur = (z - s_cur * eps_pred) / a_cur

            if i == num_steps - 1:
                z = x0_cur
            else:
                t_next = ts[i + 1]
                a_next, s_next = self.alphas[t_next], self.sigmas[t_next]
                h = self.lambdas[t_next] - self.lambdas[t_cur]
                phi_1 = -math.expm1(-h)

                if i == 0 or (lower_order_final and i == num_steps - 2):
                    D = x0_cur
                else:
                    r = h_prev / h
                    D = (1.0 + 0.5 / r) * x0_cur - (0.5 / r) * x0_prev

                z = (s_next / s_cur) * z + (a_next * phi_1) * D
                x0_prev = x0_cur
                h_prev = h

            if self.mode == "uncond":
                z = self.project_to_subspace(z, batch)

        return (x_ref + z) if self.mode == "cond" else z

    def sample(
        self,
        solver: str,
        shape: Tuple[int, ...],
        num_steps: int,
        model_kwargs: Dict,
        **kwargs,
    ) -> torch.Tensor:
        if solver == "ddim":
            return self.sample_ddim(shape=shape, num_steps=num_steps, model_kwargs=model_kwargs, **kwargs)
        if solver == "dpmpp2m":
            return self.sample_dpmpp_2m(shape=shape, num_steps=num_steps, model_kwargs=model_kwargs, **kwargs)
        raise ValueError(f"Unknown fast diffusion solver: {solver}")
