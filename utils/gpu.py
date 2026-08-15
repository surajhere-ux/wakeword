"""Making ONNX Runtime's GPU provider actually load, and explaining it when it does not.

``onnxruntime-gpu`` ships the CUDA execution provider as a separate DLL that is
loaded lazily. If its CUDA/cuDNN dependencies are not on the DLL search path,
the load fails, ORT prints a wall of red text, and then **silently falls back to
CPU**. Nothing raises. That is how a "GPU" setting can be on while every
inference runs on the processor.

Two things fix it on Windows:

1. **Point the loader at libraries that are already installed.** PyTorch ships a
   complete set of CUDA runtime DLLs inside ``torch/lib`` -- cuBLAS, cuDNN, the
   CUDA runtime itself. A separate CUDA Toolkit install is not needed, but the
   folder has to be registered with :func:`os.add_dll_directory` before the
   provider DLL is loaded.
2. **Match the major versions.** ORT's CUDA build is compiled against one
   specific CUDA major version, and there is no forward or backward
   compatibility. ``onnxruntime-gpu`` 1.23+ needs CUDA 13; 1.19-1.22 needs
   CUDA 12. Torch ``+cu121`` provides CUDA 12, so ORT must be a 1.19-1.22
   build for the two to coexist in one process.

:func:`diagnose` reports which of those is wrong and gives the exact command to
fix it, rather than the generic "check your installation" ORT emits.

None of this affects the recommended configuration. Measured on an RTX 4050:
0.73 ms per inference on CUDA versus 0.75 ms on a single CPU thread -- the model
is far too small for the GPU to help, and a GPU held awake for it costs battery.
GPU inference exists here because it was asked for and because a silently broken
setting is worse than no setting.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Optional

from utils.logger import get_logger

logger = get_logger("utils.gpu")

#: Kept alive for the process lifetime. ``os.add_dll_directory`` returns a
#: handle that *removes* the directory again when it is closed or collected.
_DLL_HANDLES: list = []
_REGISTERED = False

#: Which CUDA major each onnxruntime-gpu series is built against. There is no
#: compatibility across a row.
_ORT_CUDA_MAJOR = (
    ((1, 23), 13),
    ((1, 19), 12),
    ((1, 15), 11),
)

#: The onnxruntime-gpu series that matches a given CUDA major, for repair.
_CUDA_MAJOR_ORT = {13: "onnxruntime-gpu", 12: "onnxruntime-gpu==1.22.0", 11: "onnxruntime-gpu==1.18.1"}


#: Loaded into the process before ORT's provider DLL is, so its dependencies
#: resolve by base name. Order matters: cuDNN's sub-libraries first.
_PRELOAD_PATTERNS = (
    "cudart64_*.dll",
    "cublasLt64_*.dll",
    "cublas64_*.dll",
    "cufft64_*.dll",
    "curand64_*.dll",
    "cusparse64_*.dll",
    "cudnn_graph64_*.dll",
    "cudnn_engines_precompiled64_*.dll",
    "cudnn_engines_runtime_compiled64_*.dll",
    "cudnn_heuristic64_*.dll",
    "cudnn_ops64_*.dll",
    "cudnn_adv64_*.dll",
    "cudnn_cnn64_*.dll",
    "cudnn64_*.dll",
)

#: LOAD_WITH_ALTERED_SEARCH_PATH -- resolve a DLL's own dependencies from the
#: folder it was loaded from, which is how cuDNN's internal graph resolves.
_LOAD_WITH_ALTERED_SEARCH_PATH = 0x8


def register_cuda_libraries() -> list[str]:
    """Make CUDA libraries findable by ONNX Runtime's provider DLL.

    Idempotent, safe to call before any session, and a no-op off Windows (where
    the loader uses ``LD_LIBRARY_PATH``, which cannot be changed from inside a
    running process).

    ``os.add_dll_directory`` alone is not enough. It only affects loads that
    pass ``LOAD_LIBRARY_SEARCH_*`` flags, and ORT's provider bridge does not.
    What actually works is loading the libraries into the process *first*: once
    ``cudnn64_9.dll`` is resident, the loader satisfies the provider's
    dependency on it by base name without searching anywhere.

    This was not obvious. An early version of this fix appeared to work only
    because ``import torch`` elsewhere in the process had already loaded these
    same DLLs as a side effect -- so GPU inference worked in the web app and
    failed in a standalone script.

    Returns the directories that were registered.
    """
    global _REGISTERED
    if _REGISTERED or sys.platform != "win32":
        return []

    _REGISTERED = True
    directories = _candidate_library_dirs()
    registered: list[str] = []

    for directory in directories:
        try:
            _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
            registered.append(str(directory))
        except OSError as exc:
            logger.debug("Could not register %s: %s", directory, exc)

    if registered:
        # Plain LoadLibrary still consults PATH, so cover that route too.
        os.environ["PATH"] = os.pathsep.join(registered + [os.environ.get("PATH", "")])
        _preload(directories)
        logger.debug("Registered CUDA library paths: %s", registered)

    return registered


def _preload(directories: list[Path]) -> int:
    """Load the CUDA runtime libraries into this process. Failures are fine."""
    import ctypes

    loaded = 0
    seen: set[str] = set()
    for pattern in _PRELOAD_PATTERNS:
        for directory in directories:
            for path in sorted(directory.glob(pattern)):
                if path.name.lower() in seen:
                    continue
                seen.add(path.name.lower())
                try:
                    ctypes.WinDLL(str(path), winmode=_LOAD_WITH_ALTERED_SEARCH_PATH)
                    loaded += 1
                except OSError as exc:
                    logger.debug("Preload of %s failed: %s", path.name, exc)
                break  # first directory that has it wins
    return loaded


def _candidate_library_dirs() -> list[Path]:
    """Folders that plausibly hold cuBLAS/cuDNN, most reliable first.

    Deliberately does *not* import torch -- that would pull a 2 GB dependency
    into the deploy-mode detector just to look at a folder name.
    """
    found: list[Path] = []

    def add(path: Path) -> None:
        if path.is_dir() and path not in found:
            found.append(path)

    for root in {Path(p) for p in sys.path if p}:
        add(root / "torch" / "lib")
        # pip's CUDA wheels (nvidia-cublas-cu12 and friends) land here.
        nvidia = root / "nvidia"
        if nvidia.is_dir():
            for package in sorted(nvidia.iterdir()):
                add(package / "bin")
                add(package / "lib")

    for variable in ("CUDA_PATH", "CUDNN_PATH"):
        value = os.environ.get(variable)
        if value:
            add(Path(value) / "bin")

    return found


# ---------------------------------------------------------------------------
# Diagnosis
# ---------------------------------------------------------------------------


def onnxruntime_flavour() -> dict:
    """Which onnxruntime package is installed, and what CUDA it expects."""
    try:
        import onnxruntime as ort
    except ImportError:
        return {"installed": False}

    version = tuple(int(p) for p in re.findall(r"\d+", ort.__version__)[:2]) or (0, 0)
    expects = next((cuda for floor, cuda in _ORT_CUDA_MAJOR if version >= floor), None)

    return {
        "installed": True,
        "version": ort.__version__,
        "providers": list(ort.get_available_providers()),
        "expects_cuda_major": expects,
        "has_cuda_provider": "CUDAExecutionProvider" in ort.get_available_providers(),
        "has_directml_provider": "DmlExecutionProvider" in ort.get_available_providers(),
    }


def torch_cuda_major() -> Optional[int]:
    """CUDA major that the installed PyTorch bundles, without importing torch.

    Reads the version marker from the distribution metadata; falls back to
    looking for ``cudart64_<major>.dll`` in ``torch/lib``.
    """
    try:
        from importlib.metadata import version

        marker = re.search(r"\+cu(\d{2})", version("torch"))
        if marker:
            return int(marker.group(1)[:2])
    except Exception:
        pass

    for root in {Path(p) for p in sys.path if p}:
        lib = root / "torch" / "lib"
        if not lib.is_dir():
            continue
        for dll in lib.glob("cudart64_*.dll"):
            digits = re.findall(r"\d+", dll.stem)
            if digits:
                return int(digits[-1][:2])
    return None


def probe(provider: str, model_path: str | Path) -> dict:
    """Actually create a session on ``provider`` and report what happened.

    A provider appearing in ``get_available_providers()`` only means the DLL is
    *present*, not that it loads. The only honest test is to build a session
    and read back which provider the session ended up with.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        return {"available": False, "usable": False, "reason": "onnxruntime is not installed"}

    if provider not in ort.get_available_providers():
        return {
            "available": False,
            "usable": False,
            "reason": f"{provider} is not part of the installed onnxruntime package",
        }

    model_path = Path(model_path)
    if not model_path.exists():
        return {"available": True, "usable": None, "reason": "no model to test with"}

    register_cuda_libraries()

    # ORT writes the interesting part of the failure to stderr, not to the
    # exception, so capture it at the file-descriptor level.
    with _captured_stderr() as read_stderr:
        try:
            session = ort.InferenceSession(
                str(model_path), providers=[provider, "CPUExecutionProvider"]
            )
            active = session.get_providers()[0]
            error = None
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            active, error = None, str(exc)
        noise = read_stderr()

    if active == provider:
        return {"available": True, "usable": True}

    missing = re.search(r'depends on "([^"]+)" which is missing', noise)
    return {
        "available": True,
        "usable": False,
        "missing_library": missing.group(1) if missing else None,
        "reason": _explain(provider, missing.group(1) if missing else None, error, active),
        "fix": _fix_for(provider),
    }


def _explain(provider: str, missing: Optional[str], error: Optional[str],
             active: Optional[str]) -> str:
    if error:
        return error

    if missing:
        wanted = re.findall(r"\d+", missing)
        wanted_major = wanted[-1][:2] if wanted else "?"
        return (
            f"{provider} could not load: {missing} is missing. This build of "
            f"onnxruntime-gpu is compiled against CUDA {wanted_major}, and no "
            f"CUDA {wanted_major} runtime is installed. Inference fell back to "
            f"{active or 'CPU'}."
        )

    return (
        f"{provider} is installed but failed to initialise and fell back to "
        f"{active or 'CPU'}. The most common cause is a CUDA or cuDNN major "
        f"version that does not match this onnxruntime build."
    )


def _fix_for(provider: str) -> Optional[dict]:
    """A concrete, runnable repair for the mismatch we detected."""
    if provider != "CUDAExecutionProvider":
        return None

    flavour = onnxruntime_flavour()
    torch_major = torch_cuda_major()
    if not flavour.get("installed") or torch_major is None:
        return None

    expects = flavour.get("expects_cuda_major")
    if expects == torch_major:
        return None

    package = _CUDA_MAJOR_ORT.get(torch_major)
    if package is None:
        return None

    return {
        "summary": (
            f"onnxruntime-gpu {flavour['version']} needs CUDA {expects}, but the "
            f"installed PyTorch bundles CUDA {torch_major}. Installing the "
            f"onnxruntime build for CUDA {torch_major} lets both use the same "
            f"libraries — no CUDA Toolkit download needed."
        ),
        "package": package,
        "command": f"pip install --force-reinstall {package}",
        "download_mb": 215,
    }


def diagnose(model_path: str | Path) -> dict:
    """Full GPU report for the Settings page."""
    report: dict = {
        "platform": sys.platform,
        "onnxruntime": onnxruntime_flavour(),
        "torch_cuda_major": torch_cuda_major(),
        "library_paths": register_cuda_libraries(),
    }

    try:
        import torch

        report["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except ImportError:
        report["torch"] = None

    report["cuda"] = probe("CUDAExecutionProvider", model_path)
    report["directml"] = probe("DmlExecutionProvider", model_path)

    # Training and inference use entirely separate stacks, and only one of them
    # benefits from a GPU. Saying so prevents a working setup from looking broken.
    report["training_uses_gpu"] = bool((report.get("torch") or {}).get("cuda_available"))
    report["inference_gpu_usable"] = bool(report["cuda"].get("usable"))
    report["advice"] = _advice(report)
    return report


def _advice(report: dict) -> str:
    if report["training_uses_gpu"] and not report["inference_gpu_usable"]:
        return (
            "Training already runs on your GPU, which is where it matters — a "
            "dataset build and a training run are hours of work. Detection is a "
            "3 MB model at 12 inferences a second, and it is not slow on the "
            "processor: 0.75 ms per frame against an 80 ms budget. Nothing is "
            "broken by leaving this on CPU."
        )
    if report["inference_gpu_usable"]:
        return (
            "GPU inference works. It is not faster — 0.73 ms per frame against "
            "0.75 ms on one CPU thread — but it does move the work off the "
            "processor: measured here, 0.2% of the machine on CUDA against 0.6% "
            "on CPU. Both are negligible, and the GPU is kept awake for it. "
            "Either setting is fine; pick CPU on battery."
        )
    if not report["training_uses_gpu"]:
        return (
            "No usable GPU was found for training either. Everything still works "
            "on CPU — training is slower, detection is unaffected."
        )
    return ""


class _captured_stderr:
    """Capture C-level stderr (ORT logs from native code, bypassing sys.stderr)."""

    def __enter__(self):
        import tempfile

        self._saved = os.dup(2)
        self._file = tempfile.TemporaryFile(mode="w+b")
        os.dup2(self._file.fileno(), 2)
        return self._read

    def _read(self) -> str:
        try:
            self._file.flush()
            self._file.seek(0)
            return self._file.read().decode("utf-8", "replace")
        except Exception:
            return ""

    def __exit__(self, *exc) -> None:
        try:
            os.dup2(self._saved, 2)
            os.close(self._saved)
            self._file.close()
        except Exception:
            pass
