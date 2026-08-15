"""GPU provider resolution.

The failure this guards against is silent: ONNX Runtime's CUDA provider fails
to load, prints to stderr from native code, and falls back to CPU without
raising. Every session still works, every inference still returns, and the
"GPU" setting is simply a lie.
"""

from __future__ import annotations

import sys

import pytest

from utils import gpu


def test_flavour_reports_the_cuda_major_it_was_built_for():
    flavour = gpu.onnxruntime_flavour()
    if not flavour["installed"]:
        pytest.skip("onnxruntime is not installed")

    assert flavour["version"]
    if flavour["has_cuda_provider"]:
        # A GPU build with no known CUDA major means the version table needs
        # updating -- and an unknown major is how a mismatch goes unnoticed.
        assert flavour["expects_cuda_major"] in (11, 12, 13)


def test_register_is_idempotent_and_never_raises():
    first = gpu.register_cuda_libraries()
    second = gpu.register_cuda_libraries()
    assert second == []  # already done
    if sys.platform != "win32":
        assert first == []


def test_probe_reports_the_provider_the_session_actually_got(tmp_path):
    """`available` is about the DLL existing; `usable` is about it loading."""
    missing = gpu.probe("CUDAExecutionProvider", tmp_path / "nope.onnx")
    assert missing["usable"] in (None, False)

    unknown = gpu.probe("NotARealExecutionProvider", tmp_path / "nope.onnx")
    assert unknown["available"] is False
    assert unknown["usable"] is False


def test_diagnose_separates_training_from_inference(tmp_path):
    """Torch on CUDA while ORT is on CPU is a real, and confusing, state."""
    report = gpu.diagnose(tmp_path / "nope.onnx")

    assert "training_uses_gpu" in report
    assert "inference_gpu_usable" in report
    # They are answered by different stacks and must never be conflated.
    assert isinstance(report["training_uses_gpu"], bool)
    assert isinstance(report["inference_gpu_usable"], bool)
    assert isinstance(report["advice"], str)


@pytest.mark.skipif(sys.platform != "win32", reason="DLL search paths are a Windows concern")
def test_cuda_provider_loads_without_importing_torch():
    """Regression: the first version of this fix only worked by accident.

    `os.add_dll_directory` does not affect ORT's provider loader. GPU inference
    appeared to work purely because `import torch` elsewhere in the process had
    already pulled cuDNN into memory -- so it worked in the web app and failed
    in a standalone script. The libraries must be preloaded explicitly.
    """
    import subprocess
    from pathlib import Path

    model = Path("models/wake_word.onnx")
    flavour = gpu.onnxruntime_flavour()
    if not model.exists() or not flavour.get("has_cuda_provider"):
        pytest.skip("no GPU build or no model to test with")
    if flavour.get("expects_cuda_major") != gpu.torch_cuda_major():
        pytest.skip("onnxruntime and the installed CUDA do not match")

    script = (
        "import sys; sys.path.insert(0, %r)\n"
        "from utils.gpu import register_cuda_libraries\n"
        "register_cuda_libraries()\n"
        "import onnxruntime as ort\n"
        "s = ort.InferenceSession(%r, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])\n"
        "print(s.get_providers()[0])\n"
        "assert 'torch' not in sys.modules, 'torch was imported; the test proves nothing'\n"
    ) % (str(Path.cwd()), str(model))

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stderr[-800:]
    assert "CUDAExecutionProvider" in result.stdout, (
        "CUDA fell back to CPU in a process that never imported torch:\n"
        + result.stderr[-800:]
    )
