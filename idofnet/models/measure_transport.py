"""Measure Transport Conditioner — zero-shot adaptation via optimal transport.

This module implements Layer 3 of the IDOF-Net architecture: the Measure
Transport Conditioner.  It enables generalization to unseen pathology classes
by transporting the learned operator parameter distribution from base classes
to novel classes.

Mathematical formulation
------------------------
Prior learning (base classes):
    Θ ~ N(m_0, Σ_0)

Transport mechanism (novel classes):
    Given support set S = {(x_i, y_i)}_{i=1}^K, we seek transport map T_S
    such that μ_S = T_S # μ_0 minimises the support set loss.

    Energy functional:
        E_S(θ) = Σ_{(x,y)∈S} ‖G_θ(x) − y‖²_{L²}  +  λ · R(G_θ)

Adaptation algorithm:
    1. Sample θ_0 ~ μ_0
    2. Perform N gradient descent steps on E_S
    3. Final θ* is the transported parameter
    4. Inference: y_q = G_{θ*}(x_q)

This creates a functional architecture that morphs its mathematical properties
based on the geometric evidence provided by the support set.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


class OperatorPrior(nn.Module):
    """Learned Gaussian distribution over operator parameters.

    During base training on the source dataset (e.g. BraTS), this module
    tracks the running mean and covariance of the operator flow block
    parameters, forming the prior distribution N(m_0, Σ_0).

    Parameters
    ----------
    param_dim : int
        Total number of operator parameters (flattened).
    use_diagonal_cov : bool
        If True, use diagonal covariance for efficiency.
        If False, use full covariance matrix.
    momentum : float
        Exponential moving average momentum for updates.
    """

    def __init__(
        self,
        param_dim: int,
        use_diagonal_cov: bool = True,
        momentum: float = 0.99,
    ) -> None:
        super().__init__()
        self.param_dim = param_dim
        self.use_diagonal_cov = use_diagonal_cov
        self.momentum = momentum

        # Prior mean m_0
        self.register_buffer("mean", torch.zeros(param_dim))
        # Prior variance (diagonal) or covariance (full)
        if use_diagonal_cov:
            self.register_buffer("variance", torch.ones(param_dim))
        else:
            self.register_buffer(
                "covariance", torch.eye(param_dim)
            )

        # Track whether prior has been initialized
        self.register_buffer(
            "initialized", torch.tensor(False, dtype=torch.bool)
        )
        self.register_buffer("num_updates", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def update(self, params: Tensor) -> None:
        """Update the prior distribution with a new parameter observation.

        Parameters
        ----------
        params : Tensor, shape (param_dim,)
            Flattened operator parameters from a training step.
        """
        alpha = self.momentum if self.initialized else 0.0

        # Update mean with EMA
        self.mean.mul_(alpha).add_(params, alpha=1.0 - alpha)

        # Update variance / covariance
        diff = params - self.mean
        if self.use_diagonal_cov:
            self.variance.mul_(alpha).add_(diff.pow(2), alpha=1.0 - alpha)
        else:
            outer = torch.outer(diff, diff)
            self.covariance.mul_(alpha).add_(outer, alpha=1.0 - alpha)

        self.initialized.fill_(True)
        self.num_updates.add_(1)

    def sample(self, num_samples: int = 1) -> Tensor:
        """Sample parameter vectors from the prior distribution.

        Parameters
        ----------
        num_samples : int
            Number of parameter vectors to sample.

        Returns
        -------
        Tensor, shape (num_samples, param_dim)
        """
        if self.use_diagonal_cov:
            std = self.variance.clamp(min=1e-8).sqrt()
            eps = torch.randn(num_samples, self.param_dim, device=self.mean.device)
            return self.mean.unsqueeze(0) + eps * std.unsqueeze(0)
        else:
            # Cholesky decomposition for sampling
            L = torch.linalg.cholesky(
                self.covariance + 1e-6 * torch.eye(
                    self.param_dim, device=self.mean.device
                )
            )
            eps = torch.randn(num_samples, self.param_dim, device=self.mean.device)
            return self.mean.unsqueeze(0) + (eps @ L.T)

    def log_prob(self, params: Tensor) -> Tensor:
        """Compute log probability under the prior.

        Parameters
        ----------
        params : Tensor, shape (..., param_dim)

        Returns
        -------
        Tensor, shape (...)
        """
        diff = params - self.mean
        if self.use_diagonal_cov:
            var = self.variance.clamp(min=1e-8)
            log_p = -0.5 * (
                diff.pow(2) / var + var.log()
            ).sum(dim=-1)
        else:
            precision = torch.linalg.inv(
                self.covariance + 1e-6 * torch.eye(
                    self.param_dim, device=self.mean.device
                )
            )
            log_p = -0.5 * (diff @ precision * diff).sum(dim=-1)
        return log_p


class MeasureTransportConditioner(nn.Module):
    """Zero-shot adaptation via Wasserstein gradient flow.

    Given a pretrained IDOF-Net and a small support set from a novel
    pathology, this module adapts the operator parameters by performing
    gradient descent on the support set energy functional, approximating
    the optimal transport map from the prior to the posterior.

    Parameters
    ----------
    model : nn.Module
        The pretrained IDOF-Net model.
    n_adaptation_steps : int
        Number of gradient descent steps on the support set.
    adaptation_lr : float
        Learning rate for adaptation.
    regularization_lambda : float
        Weight λ for the regularization term R(G_θ).
    prior_weight : float
        Weight for the prior log-probability penalty (prevents drift).
    use_prior_constraint : bool
        If True, add prior log-probability as regularization.
    """

    def __init__(
        self,
        model: nn.Module,
        n_adaptation_steps: int = 10,
        adaptation_lr: float = 0.01,
        regularization_lambda: float = 0.01,
        prior_weight: float = 0.1,
        use_prior_constraint: bool = True,
    ) -> None:
        super().__init__()
        self.n_steps = n_adaptation_steps
        self.adaptation_lr = adaptation_lr
        self.reg_lambda = regularization_lambda
        self.prior_weight = prior_weight
        self.use_prior_constraint = use_prior_constraint

        # Store reference to the model (not registered as submodule)
        self.model = model

        # Build operator prior from current model parameters
        operator_params = self._flatten_operator_params(model)
        self.prior = OperatorPrior(
            param_dim=operator_params.shape[0],
            use_diagonal_cov=True,
        )

    @staticmethod
    def _flatten_operator_params(model: nn.Module) -> Tensor:
        """Flatten all operator flow parameters into a single vector."""
        params = []
        for p in model.get_operator_parameters():
            params.append(p.data.reshape(-1))
        return torch.cat(params)

    @staticmethod
    def _unflatten_operator_params(
        model: nn.Module, flat_params: Tensor
    ) -> None:
        """Load flattened parameters back into the model's operator flow."""
        offset = 0
        for p in model.get_operator_parameters():
            numel = p.numel()
            p.data.copy_(
                flat_params[offset : offset + numel].reshape(p.shape)
            )
            offset += numel

    def update_prior(self, model: nn.Module) -> None:
        """Update the prior distribution with current model parameters.

        Call this during base training to build the prior N(m_0, Σ_0).

        Parameters
        ----------
        model : nn.Module
            The IDOF-Net model after a training step.
        """
        flat_params = self._flatten_operator_params(model)
        self.prior.update(flat_params)

    def _compute_energy(
        self,
        model: nn.Module,
        support_images: Tensor,
        support_masks: Tensor,
    ) -> Tensor:
        """Compute the energy functional E_S(θ) on the support set.

        E_S(θ) = Σ ‖G_θ(x) − y‖²_{L²}  +  λ · ‖∇_x G_θ‖²_{L²}

        Parameters
        ----------
        model : nn.Module
            The model with current parameters.
        support_images : Tensor, shape (K, C, *spatial)
            Support set images.
        support_masks : Tensor, shape (K, 1, *spatial)
            Support set ground-truth masks.

        Returns
        -------
        Tensor
            Scalar energy value.
        """
        output = model(support_images)
        pred = output["segmentation"]

        # L² reconstruction loss
        l2_loss = torch.mean((pred - support_masks.float()) ** 2)

        # Sobolev regularization (gradient magnitude of output)
        reg = torch.tensor(0.0, device=pred.device)
        ndim = pred.ndim - 2
        for d in range(ndim):
            slices_fwd = [slice(None)] * pred.ndim
            slices_bwd = [slice(None)] * pred.ndim
            slices_fwd[d + 2] = slice(1, None)
            slices_bwd[d + 2] = slice(None, -1)
            grad_d = pred[slices_fwd] - pred[slices_bwd]
            reg = reg + grad_d.pow(2).mean()

        energy = l2_loss + self.reg_lambda * reg

        # Prior constraint
        if self.use_prior_constraint:
            flat_params = self._flatten_operator_params(model)
            prior_penalty = -self.prior.log_prob(flat_params)
            energy = energy + self.prior_weight * prior_penalty

        return energy

    @torch.enable_grad()
    def adapt(
        self,
        support_images: Tensor,
        support_masks: Tensor,
        return_trajectory: bool = False,
    ) -> tuple[nn.Module, Optional[list[float]]]:
        """Adapt the model to a novel pathology using the support set.

        Implements the measure transport adaptation algorithm:
        1. Clone model and sample initial parameters from prior
        2. Perform N gradient descent steps on E_S(θ)
        3. Return the adapted model

        Parameters
        ----------
        support_images : Tensor, shape (K, C, *spatial)
            Support set images (K-shot).
        support_masks : Tensor, shape (K, 1, *spatial)
            Support set segmentation masks.
        return_trajectory : bool
            If True, return the energy values at each adaptation step.

        Returns
        -------
        adapted_model : nn.Module
            Model with transported parameters θ*.
        energy_trajectory : list of float or None
            Energy values during adaptation (if requested).
        """
        # Clone the model for adaptation (don't modify the original)
        adapted_model = copy.deepcopy(self.model)
        adapted_model.train()

        # Sample initial operator parameters from prior
        if self.prior.initialized:
            theta_0 = self.prior.sample(num_samples=1).squeeze(0)
            self._unflatten_operator_params(adapted_model, theta_0)

        # Only adapt operator parameters (freeze encoder and output head)
        operator_params = adapted_model.get_operator_parameters()
        optimizer = torch.optim.Adam(
            operator_params, lr=self.adaptation_lr
        )

        energy_trajectory: list[float] = []

        for step in range(self.n_steps):
            optimizer.zero_grad()
            energy = self._compute_energy(
                adapted_model, support_images, support_masks
            )
            energy.backward()
            optimizer.step()

            if return_trajectory:
                energy_trajectory.append(energy.item())

        adapted_model.eval()

        if return_trajectory:
            return adapted_model, energy_trajectory
        return adapted_model, None

    def zero_shot_predict(
        self,
        support_images: Tensor,
        support_masks: Tensor,
        query_images: Tensor,
    ) -> dict[str, Tensor]:
        """Full zero-shot prediction pipeline.

        1. Adapt model using support set
        2. Predict segmentation on query images

        Parameters
        ----------
        support_images : Tensor, shape (K, C, *spatial)
        support_masks : Tensor, shape (K, 1, *spatial)
        query_images : Tensor, shape (Q, C, *spatial)

        Returns
        -------
        dict
            Prediction dictionary from the adapted model.
        """
        adapted_model, _ = self.adapt(support_images, support_masks)

        with torch.no_grad():
            output = adapted_model(query_images)

        return output
