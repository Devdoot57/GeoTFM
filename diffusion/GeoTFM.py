"""
Geometric Trajectory Flow Matching (GeoTFM).

SE(3)-invariant (unconditional, on zero-CoM subspace X_P) and SE(3)-equivariant
(conditional, with learnable EquiPrior) Conditional Flow Matching for 3D geometric
trajectories. Uses GeoTDM's EGTN backbone as the velocity field v_theta(x_tau, tau).

Convention:
  tau = 0: prior / noise  x_0 ~ p_0
  tau = 1: data           x_1 ~ p_data
  x_tau = (1 - tau) * x_0 + tau * x_1
  u_tau = x_1 - x_0
"""

import torch
from torch_geometric.nn import global_mean_pool


def mean_flat(tensor):
    """Take the mean over all non-node dimensions (e.g. [BN, 3, T] -> [BN])."""
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


SOLVER_NFES_PER_STEP = {
    'euler': 1,
    'midpoint': 2,
    'rk4': 4,
}


class GeoTFM(object):
    """
    :param velocity_network: EGTN instance (optionally wrapped in DistributedDataParallel).
    :param device: CUDA device index or torch.device.
    :param mode: 'cond' (SE(3)-equivariant conditional FM) or 'uncond' (SO(3)-invariant FM on X_P).
    :param solver: ODE solver for sampling: 'euler', 'midpoint', or 'rk4'.
    :param num_steps: Number of ODE integration steps from tau=0 to tau=1.
    :param time_sampling: Flow-time sampling during training: 'uniform' or 'logit_normal'.
    :param logit_normal_std: Std of normal before sigmoid when time_sampling == 'logit_normal'.
    :param uniform_mix: Fraction of uniform [0, 1] samples mixed into logit_normal so endpoints stay covered.
    :param time_scale: Multiplier mapping tau in [0, 1] -> [0, time_scale] for EGTN's sinusoidal embedding.
    :param kabsch_ot: If True (uncond only), SO(3)-align x_0 to x_1 per trajectory via Kabsch SVD.
    :param sigma_0: Prior Gaussian std (default 1.0, matching GeoTDM).
    :param ref_loss_weight: Direct MSE supervision weight on EquiPrior x_ref (decoupled via detach to avoid moving-target NaNs).
    """

    def __init__(
        self,
        velocity_network,
        device,
        mode='cond',
        solver='midpoint',
        num_steps=25,
        time_sampling='uniform',
        logit_normal_std=1.0,
        uniform_mix=0.1,
        time_scale=1000.0,
        kabsch_ot=False,
        sigma_0=1.0,
        ref_loss_weight=1.0,
    ):
        assert mode in ('cond', 'uncond'), f"Unknown mode: {mode}"
        assert solver in SOLVER_NFES_PER_STEP, f"Unknown solver: {solver}"
        assert time_sampling in ('uniform', 'logit_normal'), f"Unknown time_sampling: {time_sampling}"

        if hasattr(velocity_network, 'module'):
            self.learn_ref_frame = velocity_network.module.learn_ref_frame
        else:
            self.learn_ref_frame = velocity_network.learn_ref_frame

        self.velocity_network = velocity_network
        self.device = device
        self.mode = mode
        self.solver = solver
        self.num_steps = int(num_steps)
        self.time_sampling = time_sampling
        self.logit_normal_std = float(logit_normal_std)
        self.uniform_mix = float(uniform_mix)
        self.time_scale = float(time_scale)
        self.kabsch_ot = bool(kabsch_ot)
        self.sigma_0 = float(sigma_0)
        self.ref_loss_weight = float(ref_loss_weight)
        self.ref_frame_cache = None

    def project_to_subspace(self, x, batch):
        """Zero-center each trajectory across all nodes and frames: P(x) in X_P. x: [BN, D, T]."""
        x_mean = global_mean_pool(x.mean(dim=-1), batch)  # [B, D]
        return x - x_mean[batch].unsqueeze(-1)

    @torch.no_grad()
    def kabsch_align(self, x0, x1, batch):
        """Align each zero-centered noise trajectory x0 to data trajectory x1 via optimal R in SO(3).

        Both x0 and x1 are assumed already projected to X_P.
        Returns R* x0 (still in X_P, preserving SO(3)-invariance of p_0).
        """
        assert x0.size(1) == 3, "Kabsch alignment requires 3D coordinates"
        aligned = torch.empty_like(x0)
        num_graphs = int(batch.max().item()) + 1

        for g in range(num_graphs):
            mask = (batch == g)
            p0 = x0[mask].permute(0, 2, 1).reshape(-1, 3)  # [N_g * T, 3]
            p1 = x1[mask].permute(0, 2, 1).reshape(-1, 3)  # [N_g * T, 3]

            # Cross-covariance H = p0^T p1 -> SVD(H) = U S V^T
            H = p0.transpose(0, 1) @ p1  # [3, 3]
            U, _, Vt = torch.linalg.svd(H)
            V = Vt.transpose(0, 1)

            # Enforce det(R) = +1 
            det = torch.linalg.det(V @ U.transpose(0, 1))
            d = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
            D = torch.eye(3, device=x0.device, dtype=x0.dtype)
            D[2, 2] = d
            R = V @ D @ U.transpose(0, 1)  # [3, 3]

            # Apply R to [N_g, 3, T] -> R @ x0_g
            aligned[mask] = torch.einsum('ij,njt->nit', R, x0[mask])

        return aligned

    def sample_time(self, num_batch, device):
        """Sample per-graph flow times tau in [0, 1], shape [B]."""
        if self.time_sampling == 'uniform':
            return torch.rand(num_batch, device=device)

        # Logit-normal mixed with a small uniform fraction so endpoints near 0 and 1 stay covered
        z = torch.randn(num_batch, device=device) * self.logit_normal_std
        tau_ln = torch.sigmoid(z)
        if self.uniform_mix > 0.0:
            tau_u = torch.rand(num_batch, device=device)
            use_u = (torch.rand(num_batch, device=device) < self.uniform_mix)
            return torch.where(use_u, tau_u, tau_ln)
        return tau_ln

    def get_ref_frame(self, model_kwargs):
        if self.mode == 'uncond':
            return None

        if self.ref_frame_cache is not None:
            return self.ref_frame_cache

        if not self.learn_ref_frame:
            cond_mask = model_kwargs['cond_mask'].view(-1).bool()
            x_cond = model_kwargs['x_given'][..., cond_mask]  # [BN, 3, T_c]
            batch = model_kwargs['batch']
            x_ref = global_mean_pool(x_cond.mean(dim=-1), batch)[batch].unsqueeze(-1)
        else:
            x_ref = self.velocity_network(diffusion_t=None, x=None, compute_ref=True, **model_kwargs)

        self.ref_frame_cache = x_ref
        return x_ref

    def clear_ref_frame(self):
        self.ref_frame_cache = None

    def predict_velocity(self, x_tau, tau, model_kwargs):
        """Evaluate v_theta(x_tau, tau[, x_c]). tau has shape [BN] in [0, 1]."""
        if self.mode == 'uncond':
            x_tau = self.project_to_subspace(x_tau, model_kwargs['batch'])

        v_pred, _ = self.velocity_network(
            diffusion_t=tau * self.time_scale,
            x=x_tau,
            **model_kwargs,
        )

        if self.mode == 'uncond':
            v_pred = self.project_to_subspace(v_pred, model_kwargs['batch'])

        return v_pred

    def training_losses(self, x_start, tau=None, model_kwargs=None, noise=None):
        """
        Compute Conditional Flow Matching MSE loss.

        Note: parameter is named `x_start` (ground-truth data x_1) for API parity with GeoTDM.
        Returns dict {'loss': [BN], 'mse': [BN]}.
        """
        if model_kwargs is None:
            model_kwargs = {}

        batch = model_kwargs['batch']
        x_1 = x_start  # [BN, 3, T]

        if noise is None:
            noise = torch.randn_like(x_1)

        if tau is None:
            num_batch = int(batch.max().item()) + 1
            tau_graph = self.sample_time(num_batch, x_1.device)  # [B]
            tau = tau_graph[batch]  # [BN]
        elif tau.dim() == 0:
            tau = tau.expand(x_1.size(0)).to(x_1.device)

        tau_view = tau.view(-1, 1, 1)

        # Build prior sample x_0
        self.clear_ref_frame()
        x_ref = self.get_ref_frame(model_kwargs)
        self.clear_ref_frame()

        ref_loss = None
        if self.mode == 'cond':
            if self.learn_ref_frame and self.ref_loss_weight > 0.0:
                # Supervise EquiPrior directly toward E[x_1 | x_c] and detach from x_0 to prevent moving-target explosion
                ref_loss = mean_flat((x_ref - x_1) ** 2)
                x_0 = x_ref.detach() + self.sigma_0 * noise
            else:
                x_0 = x_ref + self.sigma_0 * noise
        else:
            x_1 = self.project_to_subspace(x_1, batch)
            x_0 = self.project_to_subspace(self.sigma_0 * noise, batch)
            if self.kabsch_ot:
                x_0 = self.kabsch_align(x_0, x_1, batch)

        # Linear interpolant & conditional velocity target
        x_tau = (1.0 - tau_view) * x_0 + tau_view * x_1
        target_v = x_1 - x_0

        pred_v = self.predict_velocity(x_tau, tau, model_kwargs)
        assert pred_v.shape == target_v.shape

        mse = mean_flat((pred_v - target_v) ** 2)
        loss = mse + self.ref_loss_weight * ref_loss if ref_loss is not None else mse
        return {'mse': mse, 'loss': loss}

    @torch.no_grad()
    def calc_val_mse(self, x_start, model_kwargs=None, num_grid=9, seed=42):
        """Deterministic validation CFM MSE averaged over a uniform grid of flow times."""
        if model_kwargs is None:
            model_kwargs = {}

        gen = torch.Generator(device=x_start.device)
        gen.manual_seed(seed)

        tau_grid = torch.linspace(0.1, 0.9, num_grid, device=x_start.device)
        mse_sum = torch.zeros(x_start.size(0), device=x_start.device)

        for tau_val in tau_grid:
            noise = torch.randn(x_start.shape, generator=gen, device=x_start.device, dtype=x_start.dtype)
            out = self.training_losses(x_start=x_start, tau=tau_val, model_kwargs=model_kwargs, noise=noise)
            mse_sum = mse_sum + out['mse']

        return mse_sum / num_grid

    @torch.no_grad()
    def _ode_step(self, x, tau_scalar, dt, solver, model_kwargs):
        """Advance x from tau_scalar to tau_scalar + dt using Euler, Midpoint, or RK4."""
        bn = x.size(0)
        tau = torch.full((bn,), tau_scalar, device=x.device, dtype=x.dtype)

        if solver == 'euler':
            k1 = self.predict_velocity(x, tau, model_kwargs)
            return x + dt * k1

        elif solver == 'midpoint':
            k1 = self.predict_velocity(x, tau, model_kwargs)
            tau_mid = torch.full((bn,), tau_scalar + 0.5 * dt, device=x.device, dtype=x.dtype)
            k2 = self.predict_velocity(x + 0.5 * dt * k1, tau_mid, model_kwargs)
            return x + dt * k2

        elif solver == 'rk4':
            tau_mid = torch.full((bn,), tau_scalar + 0.5 * dt, device=x.device, dtype=x.dtype)
            # Clamp tau_end slightly below 1.0 to avoid querying the singular tau=1.0 boundary on the final step
            tau_end = torch.full((bn,), min(tau_scalar + dt, 0.99), device=x.device, dtype=x.dtype)
            k1 = self.predict_velocity(x, tau, model_kwargs)
            k2 = self.predict_velocity(x + 0.5 * dt * k1, tau_mid, model_kwargs)
            k3 = self.predict_velocity(x + 0.5 * dt * k2, tau_mid, model_kwargs)
            k4 = self.predict_velocity(x + dt * k3, tau_end, model_kwargs)
            return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        else:
            raise ValueError(f"Unknown solver: {solver}")

    @torch.no_grad()
    def sample(self, shape, model_kwargs=None, noise=None, solver=None, num_steps=None, progress=False):
        """Integrate dx/dtau = v_theta(x, tau) from tau=0 to tau=1."""
        if model_kwargs is None:
            model_kwargs = {}

        solver = self.solver if solver is None else solver
        num_steps = self.num_steps if num_steps is None else int(num_steps)
        assert solver in SOLVER_NFES_PER_STEP, f"Unknown solver: {solver}"
        assert num_steps >= 1

        self.clear_ref_frame()
        x_ref = self.get_ref_frame(model_kwargs)  # cached across all ODE steps

        if noise is None:
            noise = torch.randn(*shape, device=self.device)

        if self.mode == 'cond':
            x = x_ref + self.sigma_0 * noise
        else:
            x = self.project_to_subspace(self.sigma_0 * noise, model_kwargs['batch'])

        dt = 1.0 / num_steps
        steps = range(num_steps)
        if progress:
            from tqdm.auto import tqdm
            steps = tqdm(steps, desc=f"ODE ({solver}, {num_steps * SOLVER_NFES_PER_STEP[solver]} NFE)")

        for step in steps:
            tau_scalar = step * dt
            x = self._ode_step(x, tau_scalar, dt, solver, model_kwargs)

        if self.mode == 'uncond':
            x = self.project_to_subspace(x, model_kwargs['batch'])

        self.clear_ref_frame()
        return x

    def num_nfes(self, solver=None, num_steps=None):
        solver = self.solver if solver is None else solver
        num_steps = self.num_steps if num_steps is None else int(num_steps)
        return num_steps * SOLVER_NFES_PER_STEP[solver]

    # Alias for drop-in parity with GeoTDM.p_sample_loop
    p_sample_loop = sample
