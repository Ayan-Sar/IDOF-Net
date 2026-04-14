"""IDOF-Net: Infinite-Dimensional Operator Flow Network.

A mathematically rigorous, resolution-invariant architecture for zero-shot
lesion localization and severity scoring in medical imaging.

Modules:
    layers:  Core operator layers (Geometric Lifting, Operator Flow, Galerkin Spectral).
    models:  Full model architectures (IDOF-Net, Measure Transport, Severity Scorer).
    data:    Dataset loaders and episodic samplers for medical imaging.
    losses:  Composite loss functions (Dice + Spectral Regularization).
    utils:   Metrics, visualization, eigenfunction computation, I/O utilities.
"""

__version__ = "1.0.0"
__author__ = "IDOF-Net Authors"

from idofnet.models.idofnet import IDOFNet
from idofnet.models.measure_transport import MeasureTransportConditioner
from idofnet.models.severity_scorer import OperatorSpectrumSeverityScorer

__all__ = [
    "IDOFNet",
    "MeasureTransportConditioner",
    "OperatorSpectrumSeverityScorer",
]
