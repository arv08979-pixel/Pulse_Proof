"""PulseProof: contactless pulse (rPPG) from face video, plus an honest pulse-evidence report."""
from .estimator import Config, Window, analyze_window, report

__all__ = ["Config", "Window", "analyze_window", "report"]
