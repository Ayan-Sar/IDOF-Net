"""Laplace-Beltrami Eigenfunction Computation.

Computes the first K eigenfunctions of the discrete Laplace-Beltrami operator
on a regular voxel grid.  These eigenfunctions form the spectral basis for
the Galerkin discretization in the Operator Flow Block.

The discrete Laplacian is constructed as a sparse matrix and decomposed
using ARPACK via scipy.sparse.linalg.eigsh.  Eigenfunctions are cached
for efficiency.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor


class LaplaceBeltramiEigen:
    """Compute and cache Laplace-Beltrami eigenfunctions on a voxel grid.

    Parameters
    ----------
    num_eigenfunctions : int
        Number of eigenfunctions K to compute.
    spatial_shape : tuple of int
        Spatial dimensions (D, H, W) or (H, W).
    boundary : str
        Boundary condition: 'neumann' or 'dirichlet'.
    """

    def __init__(
        self,
        num_eigenfunctions: int = 256,
        spatial_shape: tuple[int, ...] = (128, 128, 128),
        boundary: str = "neumann",
    ) -> None:
        self.K = num_eigenfunctions
        self.spatial_shape = spatial_shape
        self.boundary = boundary
        self.ndim = len(spatial_shape)
        self.N = int(np.prod(spatial_shape))

        # Cache
        self._eigenfunctions: Optional[Tensor] = None
        self._eigenvalues: Optional[Tensor] = None

    def _build_laplacian_sparse(self) -> "scipy.sparse.csr_matrix":
        """Build the discrete Laplacian as a sparse matrix.

        Uses the standard finite-difference stencil on a regular grid
        with Neumann (zero-flux) or Dirichlet boundary conditions.

        Returns
        -------
        scipy.sparse.csr_matrix
            Sparse Laplacian matrix of shape (N, N).
        """
        from scipy import sparse

        N = self.N
        shape = self.spatial_shape
        ndim = self.ndim

        # Build sparse Laplacian via Kronecker products
        # For each dimension, the 1D Laplacian is a tridiagonal matrix
        laplacians_1d = []
        for d in range(ndim):
            n = shape[d]
            diag_main = -2.0 * np.ones(n)
            diag_off = np.ones(n - 1)

            # Boundary conditions
            if self.boundary == "neumann":
                diag_main[0] = -1.0
                diag_main[-1] = -1.0
            # Dirichlet: diag_main stays -2 at boundaries

            L_1d = sparse.diags(
                [diag_off, diag_main, diag_off],
                offsets=[-1, 0, 1],
                shape=(n, n),
                format="csr",
            )
            laplacians_1d.append(L_1d)

        # Full Laplacian via Kronecker sum:
        # L = L_1 ⊗ I_2 ⊗ I_3 + I_1 ⊗ L_2 ⊗ I_3 + I_1 ⊗ I_2 ⊗ L_3
        identities = [sparse.eye(s, format="csr") for s in shape]
        L = sparse.csr_matrix((N, N))

        for d in range(ndim):
            term = sparse.eye(1, format="csr")
            for d2 in range(ndim):
                if d2 == d:
                    term = sparse.kron(term, laplacians_1d[d2], format="csr")
                else:
                    term = sparse.kron(term, identities[d2], format="csr")
            L = L + term

        return L

    def compute(self) -> tuple[Tensor, Tensor]:
        """Compute eigenfunctions and eigenvalues.

        Returns
        -------
        eigenfunctions : Tensor, shape (N, K)
            Orthonormal eigenfunctions evaluated at grid points.
        eigenvalues : Tensor, shape (K,)
            Corresponding eigenvalues (non-decreasing).
        """
        if self._eigenfunctions is not None:
            return self._eigenfunctions, self._eigenvalues

        from scipy.sparse.linalg import eigsh

        # Build sparse Laplacian
        L = self._build_laplacian_sparse()

        # Compute K smallest eigenvalues (most significant modes)
        # Use shift-invert for better convergence on near-zero eigenvalues
        k = min(self.K, self.N - 2)
        eigenvalues, eigenvectors = eigsh(
            L, k=k, which="SM", sigma=0.0,
            maxiter=5000, tol=1e-6
        )

        # Sort by eigenvalue magnitude (ascending)
        idx = np.argsort(np.abs(eigenvalues))
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # Normalise eigenvectors to unit L² norm
        norms = np.sqrt(np.sum(eigenvectors ** 2, axis=0, keepdims=True))
        norms = np.maximum(norms, 1e-10)
        eigenvectors = eigenvectors / norms

        # Convert to tensors
        self._eigenfunctions = torch.from_numpy(
            eigenvectors.astype(np.float32)
        )
        self._eigenvalues = torch.from_numpy(
            eigenvalues.astype(np.float32)
        )

        return self._eigenfunctions, self._eigenvalues

    def to_device(self, device: torch.device) -> "LaplaceBeltramiEigen":
        """Move cached tensors to a device.

        Parameters
        ----------
        device : torch.device

        Returns
        -------
        self
        """
        if self._eigenfunctions is not None:
            self._eigenfunctions = self._eigenfunctions.to(device)
            self._eigenvalues = self._eigenvalues.to(device)
        return self
