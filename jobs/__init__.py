"""Background job execution with live progress reporting.

Long-running work (dataset builds, training, ONNX export, packing, EXE
builds) runs here so the UI stays responsive and can show progress, stream
logs, plot live metrics, and cancel.
"""

from jobs.runner import Job, JobCancelled, JobContext, JobRunner, get_runner

__all__ = ["Job", "JobCancelled", "JobContext", "JobRunner", "get_runner"]
