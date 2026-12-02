"""Multimodal RAG worker service (BullMQ, MongoDB Atlas, OpenAI)."""

import os

# Set before any module loads numpy, PyMuPDF or onnxruntime (`python -m app.worker` imports this
# package first): one native thread each. The pod has a quarter of a CPU, so pools sized to the
# host's cores only add CFS throttling and memory. setdefault: the deployment can still override.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "ORT_NUM_THREADS", "ORT_DISABLE_TELEMETRY"):
    os.environ.setdefault(_variable, "1")

__version__ = "0.1.0"
