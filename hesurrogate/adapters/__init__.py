"""Estimator adapters: Concrete ML catalogue, PyTorch/Brevitas QAT, ONNX.

Phase 1. Every adapter must expose the Concrete ML quantisation/compilation
interface so that ``SplitFHEPipeline`` can treat it as an opaque terminal step.
"""
