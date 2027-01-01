"""
RectPC Solver and Flow ODE Solvers for MultiMotion (arXiv:2512.07500, Sec. 3.4).

Implements:
- RectPC: High-order predictor-corrector solver in reparameterized lambda-space
  (Eq. 11: high-order extrapolation via Vandermonde system, Eq. 12: midpoint correction,
   Algorithm 1: RectPC inference procedure) supporting both forward inversion (data -> noise)
  and reverse denoising (noise -> data) for Rectified Flow video diffusion models.
- Standard flow ODE solvers:
  - DDIM / Euler (1st-order flow ODE)
  - DPM++ (2nd-order multistep solver in lambda-space, no corrector)
  - UniPC (multistep predictor-corrector in lambda-space without midpoint refinement)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch


def build_wan_flow_sigmas(
    num_inference_steps: int,
    flow_shift: float = 3.0,
    num_train_timesteps: int = 1000,
    sigma_eps: float = 0.0,
) -> np.ndarray:
    """
    Build flow-shifted sigma schedule in descending order (noise -> data):
        sigmas[0] = sigma_max ... sigmas[-1] = 0.0 (or sigma_eps).
    Length is num_inference_steps + 1.
    """
    alphas = np.linspace(1.0, 1.0 / num_train_timesteps, num_inference_steps + 1)
    sigmas = 1.0 - alphas
    sigmas = np.flip(flow_shift * sigmas / (1.0 + (flow_shift - 1.0) * sigmas))[:-1].copy()
    sigmas = np.concatenate([sigmas, [sigma_eps]]).astype(np.float64)
    return sigmas


def sigma_to_alpha_sigma(sigma: float) -> Tuple[float, float]:
    """Rectified Flow parameterization: x_t = alpha_t * x_0 + sigma_t * eps, alpha_t = 1 - sigma_t."""
    return 1.0 - sigma, sigma


def sigma_to_lambda(sigma: float, eps: float = 1e-7) -> float:
    """Reparameterization in lambda-space: lambda_t = log(alpha_t) - log(sigma_t)."""
    s = min(max(float(sigma), eps), 1.0 - eps)
    a = 1.0 - s
    return math.log(a) - math.log(s)


@dataclass
class SolverStepTrace:
    """Intermediate latent states recorded along inversion or reconstruction."""
    sigmas: List[float]
    latents: List[torch.Tensor]


class RectPCSolver:
    """
    RectPC: High-order Predictor-Corrector solver in lambda-space (Sec. 3.4, Eq. 11-12, Alg. 1).

    Works symmetrically for both:
    - direction="denoise"  : sigmas decreasing from sigma_max -> 0.0 (predict_x0=True, hh = -h < 0)
    - direction="invert"   : sigmas increasing from 0.0 -> sigma_max (predict_x0=False, hh = +h < 0)

    Using predict_x0=True for denoising and predict_x0=False (noise prediction eps_hat, Eq. 11)
    for inversion guarantees hh < 0 in BOTH directions, keeping the exponential integrator
    strictly A-stable and non-singular at both endpoints (sigma=0 and sigma=1).
    """

    def __init__(
        self,
        num_inference_steps: int = 70,
        order: int = 3,
        use_midpoint_correction: bool = True,
        midpoint_weight: float = 0.5,
        midpoint_min_sigma: float = 0.0,
        corrector_mode: str = "lambda_midpoint",  # "lambda_midpoint" (unified Alg. 1) | "midpoint" | "trapezoid"
        solver_type: str = "bh2",
        flow_shift: float = 3.0,
        num_train_timesteps: int = 1000,
        lower_order_final: bool = True,
        use_unic_corrector: bool = False,
    ):
        self.num_inference_steps = num_inference_steps
        self.order = order
        self.use_midpoint_correction = use_midpoint_correction
        self.midpoint_weight = midpoint_weight
        self.midpoint_min_sigma = midpoint_min_sigma
        self.corrector_mode = corrector_mode
        self.solver_type = solver_type
        self.flow_shift = flow_shift
        self.num_train_timesteps = num_train_timesteps
        self.lower_order_final = lower_order_final
        self.use_unic_corrector = use_unic_corrector

        self.sigmas: np.ndarray = np.array([])
        self.timesteps: np.ndarray = np.array([])
        self.direction: str = "denoise"
        self.predict_x0: bool = True

        # History buffers
        self.model_outputs: List[Optional[torch.Tensor]] = []
        self.sigma_history: List[Optional[float]] = []
        self.last_sample: Optional[torch.Tensor] = None
        self.last_order: int = 1
        self.step_index: int = 0

    def reset(self, direction: str = "denoise", num_inference_steps: Optional[int] = None) -> np.ndarray:
        """Initialize schedule and clear history buffers for a new trajectory."""
        if num_inference_steps is not None:
            self.num_inference_steps = num_inference_steps
        assert direction in ("denoise", "invert"), f"Unknown direction: {direction}"
        self.direction = direction
        self.predict_x0 = direction == "denoise"

        denoise_sigmas = build_wan_flow_sigmas(
            self.num_inference_steps,
            flow_shift=self.flow_shift,
            num_train_timesteps=self.num_train_timesteps,
        )
        if direction == "denoise":
            self.sigmas = denoise_sigmas
        else:
            # Exact reversed sigma grid for inversion: 0.0 -> sigma_max
            self.sigmas = denoise_sigmas[::-1].copy()

        self.timesteps = self.sigmas[:-1] * self.num_train_timesteps
        self.model_outputs = []
        self.sigma_history = []
        self.last_sample = None
        self.last_order = 1
        self.step_index = 0
        return self.timesteps

    def _convert_velocity(self, v_pred: torch.Tensor, sample: torch.Tensor, sigma: float) -> torch.Tensor:
        """
        Convert Rectified Flow velocity prediction v_theta = eps - x_0 into:
        - x0_hat = x_t - sigma * v_theta        (when predict_x0=True, denoising)
        - eps_hat = x_t + (1 - sigma) * v_theta (when predict_x0=False, inversion, Eq. 11)
        """
        if self.predict_x0:
            return sample - sigma * v_pred
        else:
            return sample + (1.0 - sigma) * v_pred

    def _solve_vandermonde_rhos(
        self,
        rks: List[float],
        hh: float,
        order: int,
        is_corrector: bool = False,
    ) -> Tuple[float, float, List[float]]:
        """
        Solve the Vandermonde system for multistep extrapolation weights rho_i (Eq. 11).
        Uses float64 on CPU for maximum numerical accuracy (tiny K x K system, K <= 4).
        """
        h_phi_1 = math.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1.0

        if self.solver_type == "bh1":
            B_h = hh
        elif self.solver_type == "bh2":
            B_h = h_phi_1
        else:
            raise ValueError(f"Unsupported solver_type: {self.solver_type}")

        rks_arr = np.array(rks + [1.0], dtype=np.float64)
        R_rows = []
        b_vals = []
        factorial_i = 1.0
        for i in range(1, order + 1):
            R_rows.append(np.power(rks_arr, i - 1))
            b_vals.append(h_phi_k * factorial_i / B_h)
            factorial_i *= float(i + 1)
            h_phi_k = h_phi_k / hh - 1.0 / factorial_i

        R = np.stack(R_rows, axis=0)  # (order, order)
        b = np.array(b_vals, dtype=np.float64)  # (order,)

        if is_corrector:
            if order == 1:
                rhos = [0.5]
            else:
                rhos = np.linalg.solve(R, b).tolist()
        else:
            if order == 1:
                rhos = []
            elif order == 2:
                rhos = [0.5]
            else:
                rhos = np.linalg.solve(R[:-1, :-1], b[:-1]).tolist()

        return h_phi_1, B_h, rhos

    def _multistep_predict(
        self,
        sample: torch.Tensor,
        sigma_curr: float,
        sigma_next: float,
        m0: torch.Tensor,
        order: int,
    ) -> torch.Tensor:
        """
        High-Order Extrapolation Estimator in lambda-space (Eq. 11):
            x_pred = A * x_curr - B * phi_1(h) * m_0 - B * B_h * sum_{i=1}^{k-1} rho_i * D_i
        """
        orig_dtype = sample.dtype
        x = sample.float()
        m0_f = m0.float()

        # Exact boundary cases (no singularity when sigma_curr==0 or sigma_next==0)
        if self.predict_x0 and sigma_next <= 1e-12:
            return m0_f.to(orig_dtype)
        if (not self.predict_x0) and sigma_curr <= 1e-12:
            # At sigma=0, m0 = eps_hat = x_0 + v_0 => x_next = x_0 + sigma_next * (eps_hat - x_0)
            v0 = m0_f - x
            return (x + (sigma_next - sigma_curr) * v0).to(orig_dtype)
        if (not self.predict_x0) and (1.0 - sigma_next) <= 1e-12:
            return m0_f.to(orig_dtype)

        alpha_curr, s_curr = sigma_to_alpha_sigma(sigma_curr)
        alpha_next, s_next = sigma_to_alpha_sigma(sigma_next)
        lam_curr = sigma_to_lambda(s_curr)
        lam_next = sigma_to_lambda(s_next)
        h = lam_next - lam_curr
        hh = -h if self.predict_x0 else h  # Always < 0 for both denoise and invert!

        # Gather valid historical estimates (skip boundary points with sigma == 0)
        rks: List[float] = []
        D1s: List[torch.Tensor] = []
        max_hist = min(order - 1, len(self.model_outputs) - 1)
        for i in range(1, max_hist + 1):
            si = self.sigma_history[-(i + 1)]
            if si is None or si <= 1e-12 or (1.0 - si) <= 1e-12:
                break
            mi = self.model_outputs[-(i + 1)].float()
            lam_si = sigma_to_lambda(si)
            rk = (lam_si - lam_curr) / h
            if abs(rk) < 0.2 or abs(rk) > 10.0:
                break
            rks.append(rk)
            D1s.append((mi - m0_f) / rk)

        eff_order = len(D1s) + 1
        h_phi_1, B_h, rhos_p = self._solve_vandermonde_rhos(rks, hh, eff_order, is_corrector=False)

        if self.predict_x0:
            A = s_next / s_curr
            B = alpha_next
        else:
            A = alpha_next / alpha_curr
            B = s_next

        x_pred = A * x - B * h_phi_1 * m0_f
        if len(D1s) > 0:
            pred_res = torch.zeros_like(x_pred)
            for rho, d1 in zip(rhos_p, D1s):
                pred_res = pred_res + float(rho) * d1
            x_pred = x_pred - B * B_h * pred_res

        return x_pred.to(orig_dtype)

    def _unic_correct(
        self,
        this_m: torch.Tensor,
        last_sample: torch.Tensor,
        this_sample: torch.Tensor,
        order: int,
    ) -> torch.Tensor:
        """Standard UniC corrector (used when running UniPC solver)."""
        orig_dtype = this_sample.dtype
        sigma_curr = float(self.sigmas[self.step_index])
        sigma_prev = float(self.sigmas[self.step_index - 1])

        if (self.predict_x0 and sigma_curr <= 1e-12) or ((not self.predict_x0) and sigma_prev <= 1e-12):
            return this_sample

        alpha_t, s_t = sigma_to_alpha_sigma(sigma_curr)
        alpha_s0, s_s0 = sigma_to_alpha_sigma(sigma_prev)
        lam_t = sigma_to_lambda(s_t)
        lam_s0 = sigma_to_lambda(s_s0)
        h = lam_t - lam_s0
        hh = -h if self.predict_x0 else h

        m0 = self.model_outputs[-1].float()
        x = last_sample.float()
        mt = this_m.float()

        rks: List[float] = []
        D1s: List[torch.Tensor] = []
        max_hist = min(order - 1, len(self.model_outputs) - 1)
        for i in range(1, max_hist + 1):
            si = self.sigma_history[-(i + 1)]
            if si is None or si <= 1e-12 or (1.0 - si) <= 1e-12:
                break
            mi = self.model_outputs[-(i + 1)].float()
            lam_si = sigma_to_lambda(si)
            rk = (lam_si - lam_s0) / h
            if abs(rk) < 0.2 or abs(rk) > 10.0:
                break
            rks.append(rk)
            D1s.append((mi - m0) / rk)

        eff_order = len(D1s) + 1
        h_phi_1, B_h, rhos_c = self._solve_vandermonde_rhos(rks, hh, eff_order, is_corrector=True)

        D1_t = mt - m0
        if self.predict_x0:
            A = s_t / s_s0
            B = alpha_t
        else:
            A = alpha_t / alpha_s0
            B = s_t

        corr_res = float(rhos_c[-1]) * D1_t
        for rho, d1 in zip(rhos_c[:-1], D1s):
            corr_res = corr_res + float(rho) * d1

        x_corr = A * x - B * h_phi_1 * m0 - B * B_h * corr_res
        return x_corr.to(orig_dtype)

    def step(
        self,
        model_output: torch.Tensor,
        sample: torch.Tensor,
        model_fn: Optional[Callable[[torch.Tensor, float], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Execute one RectPC step (Algorithm 1):
        1. Convert model velocity v_theta(x_t, t) into m_0 (x0_hat or eps_hat).
        2. Optional UniC correction (for UniPC baseline compatibility).
        3. Push to history buffer (up to order K).
        4. Compute high-order extrapolated prediction x_pred in lambda-space (Eq. 11).
        5. If use_midpoint_correction and model_fn is provided:
           Compute midpoint x_mid = 0.5 * (x_curr + x_pred) at sigma_mid = 0.5 * (sigma_curr + sigma_next),
           evaluate v_mid = model_fn(x_mid, t_mid), and apply midpoint correction (Eq. 12):
               x_corr = x_pred + midpoint_weight * ds * (v_mid - v_bar_pred)
           where v_bar_pred = (x_pred - x_curr) / ds, i.e.:
               x_corr = (1 - w) * x_pred + w * (x_curr + ds * v_mid).
        """
        sigma_curr = float(self.sigmas[self.step_index])
        sigma_next = float(self.sigmas[self.step_index + 1])
        ds = sigma_next - sigma_curr

        m_curr = self._convert_velocity(model_output.float(), sample.float(), sigma_curr)

        # Standard UniC corrector for UniPC baseline (keeps pre-correction m_curr intact
        # rather than mixing stale model_output with the post-correction sample).
        if self.use_unic_corrector and self.step_index > 0 and self.last_sample is not None:
            sample = self._unic_correct(m_curr, self.last_sample, sample, order=self.last_order)

        # Update history ring buffer
        self.model_outputs.append(m_curr.detach().clone())
        self.sigma_history.append(sigma_curr)
        if len(self.model_outputs) > self.order:
            self.model_outputs.pop(0)
            self.sigma_history.pop(0)

        # Determine effective order for this step
        if self.lower_order_final:
            remaining = self.num_inference_steps - self.step_index
            this_order = min(self.order, remaining, len(self.model_outputs))
        else:
            this_order = min(self.order, len(self.model_outputs))
        this_order = max(1, this_order)

        self.last_sample = sample.detach().clone()
        self.last_order = this_order

        # High-order lambda-space extrapolation (Eq. 11)
        x_pred = self._multistep_predict(sample, sigma_curr, sigma_next, m_curr, order=this_order)

        # Midpoint Predictor-Corrector refinement (Eq. 12 & Algorithm 1):
        # Evaluates velocity strictly at the interior midpoint (x_mid, sigma_mid) away from
        # both endpoint singularities (sigma=0 and sigma=1), and blends the K-order lambda-space
        # prediction x_pred with the symmetric midpoint update x_pc via midpoint_weight w.
        # Note: history ring buffer keeps m_curr at sigma_curr untouched so multistep
        # finite-difference abscissae remain strictly consistent.
        can_correct = (
            self.use_midpoint_correction
            and model_fn is not None
            and abs(ds) > 1e-12
            and (
                (not self.predict_x0)
                or (self.corrector_mode == "lambda_midpoint" and sigma_curr > self.midpoint_min_sigma)
                or (self.corrector_mode != "lambda_midpoint" and sigma_next > 1e-5)
            )
        )
        if can_correct:
            w = float(self.midpoint_weight)
            if self.corrector_mode == "lambda_midpoint":
                # True midpoint in lambda-space on interior intervals; sigma-midpoint at boundaries
                if (
                    sigma_curr > 1e-8
                    and (1.0 - sigma_curr) > 1e-8
                    and sigma_next > 1e-8
                    and (1.0 - sigma_next) > 1e-8
                ):
                    lam_mid = 0.5 * (sigma_to_lambda(sigma_curr) + sigma_to_lambda(sigma_next))
                    sigma_mid = 1.0 / (1.0 + math.exp(lam_mid))
                else:
                    sigma_mid = 0.5 * (sigma_curr + sigma_next)
                frac = (sigma_mid - sigma_curr) / ds
                x_mid = (1.0 - frac) * sample.float() + frac * x_pred.float()
                t_mid = sigma_mid * self.num_train_timesteps
                v_mid = model_fn(x_mid.to(sample.dtype), t_mid).float()
                if self.predict_x0 and sigma_curr > 1e-8:
                    m_mid = x_mid - sigma_mid * v_mid
                    ratio = sigma_next / sigma_curr
                    x_pc = ratio * sample.float() + (1.0 - ratio) * m_mid
                elif (not self.predict_x0) and (1.0 - sigma_curr) > 1e-8:
                    m_mid = x_mid + (1.0 - sigma_mid) * v_mid
                    ratio = (1.0 - sigma_next) / (1.0 - sigma_curr)
                    x_pc = ratio * sample.float() + (1.0 - ratio) * m_mid
                else:
                    x_pc = sample.float() + ds * v_mid
                x_corr = (1.0 - w) * x_pred.float() + w * x_pc
                next_sample = x_corr.to(sample.dtype)
            elif self.corrector_mode == "midpoint":
                x_mid = 0.5 * (sample.float() + x_pred.float())
                t_mid = 0.5 * (sigma_curr + sigma_next) * self.num_train_timesteps
                v_mid = model_fn(x_mid.to(sample.dtype), t_mid).float()
                x_pc = sample.float() + ds * v_mid
                x_corr = (1.0 - w) * x_pred.float() + w * x_pc
                next_sample = x_corr.to(sample.dtype)
            else:
                t_next = sigma_next * self.num_train_timesteps
                v_next = model_fn(x_pred.to(sample.dtype), t_next).float()
                x_pc = sample.float() + 0.5 * ds * (model_output.float() + v_next)
                x_corr = (1.0 - w) * x_pred.float() + w * x_pc
                next_sample = x_corr.to(sample.dtype)
        else:
            next_sample = x_pred

        self.step_index += 1
        return next_sample


def build_solver(
    name: str,
    num_inference_steps: int = 70,
    flow_shift: float = 3.0,
    rectpc_order: int = 3,
    midpoint_weight: float = 0.5,
    corrector_mode: str = "lambda_midpoint",
    midpoint_min_sigma: float = 0.0,
) -> RectPCSolver:
    """
    Factory for Rectified Flow ODE solvers:
    - "ddim" / "euler": 1st-order Euler/DDIM flow solver (order=1, no corrector)
    - "dpm++": 2nd-order multistep DPM++ in lambda-space (order=2, no corrector)
    - "unipc": 2nd-order UniPC in lambda-space (order=2, UniC corrector, no midpoint PC)
    - "rectpc": MultiMotion RectPC solver (K-order lambda-space predictor + symmetric
      lambda-space midpoint corrector; identical configuration for inversion and denoising)
    """
    key = name.lower().strip()
    if key in ("ddim", "euler"):
        return RectPCSolver(
            num_inference_steps=num_inference_steps,
            order=1,
            use_midpoint_correction=False,
            use_unic_corrector=False,
            flow_shift=flow_shift,
        )
    elif key in ("dpm++", "dpmpp"):
        return RectPCSolver(
            num_inference_steps=num_inference_steps,
            order=2,
            use_midpoint_correction=False,
            use_unic_corrector=False,
            flow_shift=flow_shift,
        )
    elif key == "unipc":
        return RectPCSolver(
            num_inference_steps=num_inference_steps,
            order=2,
            use_midpoint_correction=False,
            use_unic_corrector=True,
            flow_shift=flow_shift,
        )
    elif key == "rectpc":
        return RectPCSolver(
            num_inference_steps=num_inference_steps,
            order=rectpc_order,
            use_midpoint_correction=True,
            midpoint_weight=midpoint_weight,
            midpoint_min_sigma=midpoint_min_sigma,
            corrector_mode=corrector_mode,
            use_unic_corrector=False,
            flow_shift=flow_shift,
        )
    else:
        raise ValueError(f"Unknown solver '{name}'. Choose from: ddim, dpm++, unipc, rectpc.")
