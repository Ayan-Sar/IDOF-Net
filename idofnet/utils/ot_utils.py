"""Optimal Transport Utilities.

Provides Sinkhorn distance computation, Wasserstein distance approximation,
and transport map gradient utilities used by the Measure Transport Conditioner.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def sinkhorn_distance(
    a: Tensor,
    b: Tensor,
    cost_matrix: Tensor,
    epsilon: float = 0.1,
    max_iterations: int = 100,
    threshold: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Compute the Sinkhorn (entropic-regularised OT) distance.

    Solves the entropy-regularised optimal transport problem:
        min_{P ∈ U(a,b)} ⟨P, C⟩ + ε·H(P)

    via the Sinkhorn-Knopp algorithm.

    Parameters
    ----------
    a : Tensor, shape (B, N)
        Source distribution (row marginals).
    b : Tensor, shape (B, M)
        Target distribution (column marginals).
    cost_matrix : Tensor, shape (B, N, M)
        Pairwise cost matrix.
    epsilon : float
        Entropic regularization strength.
    max_iterations : int
        Maximum Sinkhorn iterations.
    threshold : float
        Convergence threshold on marginal error.

    Returns
    -------
    distance : Tensor, shape (B,)
        Sinkhorn distance for each sample in the batch.
    transport_plan : Tensor, shape (B, N, M)
        Optimal (soft) transport plan.
    """
    B, N, M = cost_matrix.shape

    # Gibbs kernel
    K = torch.exp(-cost_matrix / epsilon)  # (B, N, M)

    # Initialise scaling vectors
    u = torch.ones(B, N, device=a.device) / N
    v = torch.ones(B, M, device=a.device) / M

    for iteration in range(max_iterations):
        u_prev = u.clone()

        # Sinkhorn updates
        u = a / (K @ v.unsqueeze(-1)).squeeze(-1).clamp(min=1e-10)
        v = b / (K.transpose(-2, -1) @ u.unsqueeze(-1)).squeeze(-1).clamp(
            min=1e-10
        )

        # Check convergence
        err = (u - u_prev).abs().max()
        if err.item() < threshold:
            break

    # Transport plan
    transport_plan = u.unsqueeze(-1) * K * v.unsqueeze(-2)  # (B, N, M)

    # Sinkhorn distance
    distance = (transport_plan * cost_matrix).sum(dim=(-2, -1))

    return distance, transport_plan


def wasserstein_distance_approx(
    x: Tensor,
    y: Tensor,
    p: int = 2,
    epsilon: float = 0.1,
    max_iterations: int = 100,
) -> Tensor:
    """Compute the approximate Wasserstein-p distance between point clouds.

    Uses the Sinkhorn algorithm with uniform weights.

    Parameters
    ----------
    x : Tensor, shape (B, N, D)
        Source point cloud.
    y : Tensor, shape (B, M, D)
        Target point cloud.
    p : int
        Order of the Wasserstein distance (1 or 2).
    epsilon : float
        Sinkhorn regularization.
    max_iterations : int
        Maximum iterations.

    Returns
    -------
    Tensor, shape (B,)
        Approximate Wasserstein-p distances.
    """
    B, N, D = x.shape
    M = y.shape[1]

    # Cost matrix: pairwise distances^p
    cost = torch.cdist(x, y, p=2).pow(p)  # (B, N, M)

    # Uniform weights
    a = torch.ones(B, N, device=x.device) / N
    b = torch.ones(B, M, device=x.device) / M

    distance, _ = sinkhorn_distance(
        a, b, cost,
        epsilon=epsilon,
        max_iterations=max_iterations,
    )

    if p > 1:
        distance = distance.pow(1.0 / p)

    return distance


def transport_map_gradient(
    source_params: Tensor,
    target_loss_fn,
    support_data: dict,
    step_size: float = 0.01,
) -> Tensor:
    """Compute one step of the Wasserstein gradient flow for parameter transport.

    This approximates the optimal transport map T_S by taking a step
    in the Wasserstein gradient direction on the energy functional.

    Parameters
    ----------
    source_params : Tensor, shape (D,)
        Current parameter vector.
    target_loss_fn : callable
        Loss function mapping params → scalar loss on support set.
    support_data : dict
        Dictionary with support set data.
    step_size : float
        Step size for the gradient flow.

    Returns
    -------
    Tensor, shape (D,)
        Updated parameter vector after one Wasserstein gradient step.
    """
    source_params = source_params.detach().requires_grad_(True)
    loss = target_loss_fn(source_params, support_data)
    loss.backward()

    with torch.no_grad():
        updated = source_params - step_size * source_params.grad

    return updated.detach()
