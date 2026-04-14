"""Model architectures for IDOF-Net.

Provides the full IDOF-Net model, the Measure Transport Conditioner for
zero-shot adaptation, and the Operator Spectrum Severity Scorer.
"""

from idofnet.models.idofnet import IDOFNet
from idofnet.models.measure_transport import MeasureTransportConditioner, OperatorPrior
from idofnet.models.severity_scorer import OperatorSpectrumSeverityScorer

__all__ = [
    "IDOFNet",
    "MeasureTransportConditioner",
    "OperatorPrior",
    "OperatorSpectrumSeverityScorer",
]
