"""ONNX export.

The exported graph ends in a sigmoid, so the runtime contract is unchanged
even though the PyTorch module now returns logits. The front-end spec is
written next to the model as a sidecar; the detector reads it so a model is
never run against features it was not trained on.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from model.architecture import WakeWordAdvanced, WakeWordProbability, load_checkpoint
from utils.audio_utils import frontend_from_config, load_config, save_frontend_spec
from utils.logger import get_logger

logger = get_logger("model.exporter")


class ModelExporter:
    """Converts a trained checkpoint into a deployable ONNX model."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = load_config(config_path)
        self.models_dir = Path(self.config["paths"]["models_dir"])
        self.spec = frontend_from_config(self.config)

    #: Where a fresh export lands. Deliberately *not* the live model: a
    #: training run that turns out worse must never overwrite the model that
    #: works. The registry promotes a version into ``wake_word.onnx``.
    CANDIDATE_NAME = "candidate.onnx"
    ACTIVE_NAME = "wake_word.onnx"

    def export_to_onnx(self, model_path: Optional[str] = None,
                       output_path: Optional[str] = None, ctx=None) -> dict:
        model_path = model_path or str(self.models_dir / "best_model.pt")
        output_path = output_path or str(self.models_dir / self.CANDIDATE_NAME)

        if ctx:
            ctx.log(f"Loading {Path(model_path).name}")

        model = WakeWordAdvanced(self.config)
        load_checkpoint(model, model_path, map_location="cpu")
        model.eval()

        exportable = WakeWordProbability(model).eval()

        n_frames = self.spec["n_frames"]
        n_mels = self.spec["n_mels"]
        dummy = torch.randn(1, n_frames, n_mels, 1, dtype=torch.float32)

        if ctx:
            ctx.log(f"Exporting ONNX with input shape (batch, {n_frames}, {n_mels}, 1)")

        torch.onnx.export(
            exportable,
            dummy,
            output_path,
            export_params=True,
            opset_version=13,
            do_constant_folding=True,
            input_names=["mel_input"],
            output_names=["output"],
            dynamic_axes={"mel_input": {0: "batch_size"}, "output": {0: "batch_size"}},
        )

        self._write_metadata(output_path)

        # The spec travels with the model. Without it the detector cannot know
        # whether this model expects PCEN or raw log-mel dB.
        sidecar = Path(output_path).with_suffix(".frontend.json")
        save_frontend_spec(self.spec, sidecar)

        validation = self._validate(exportable, output_path, dummy)
        info = self.get_model_info(output_path)
        info["validation"] = validation
        info["frontend"] = self.spec
        info["sidecar"] = str(sidecar)

        # With no model deployed yet there is nothing to protect, so go live
        # immediately rather than making the first run take an extra step.
        active = self.models_dir / self.ACTIVE_NAME
        info["activated"] = False
        if not active.exists():
            shutil.copy2(output_path, active)
            shutil.copy2(sidecar, active.with_suffix(".frontend.json"))
            info["activated"] = True
            if ctx:
                ctx.log("No model was deployed, so this one is now live")

        if ctx:
            ctx.log(
                f"Exported {info['file_size_kb']:.0f} KB "
                f"(max PyTorch/ONNX difference {validation['max_diff']:.2e})"
            )
            if not info["activated"]:
                ctx.log("Activate it on the Models page once you are happy with it")
        logger.info("ONNX model written to %s", output_path)
        return info

    def _write_metadata(self, output_path: str) -> None:
        """Embed provenance so a stray .onnx file is still identifiable."""
        try:
            import onnx

            model = onnx.load(output_path)
            entries = {
                "wake_word": self.config["wake_word"]["phrase"],
                "frontend_version": str(self.spec["version"]),
                "normalization": str(self.spec["normalization"]),
                "n_frames": str(self.spec["n_frames"]),
                "n_mels": str(self.spec["n_mels"]),
                "sample_rate": str(self.spec["sample_rate"]),
                "output": "probability",
            }
            for key, value in entries.items():
                entry = model.metadata_props.add()
                entry.key = key
                entry.value = value
            onnx.save(model, output_path)
        except ImportError:
            logger.debug("onnx package not installed; skipping metadata embedding")
        except Exception as exc:
            logger.warning("Could not embed ONNX metadata: %s", exc)

    def _validate(self, torch_model, onnx_path: str, dummy: torch.Tensor) -> dict:
        import onnxruntime as ort

        with torch.no_grad():
            expected = torch_model(dummy).numpy().ravel()

        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        actual = session.run(
            None, {session.get_inputs()[0].name: dummy.numpy()}
        )[0].ravel()

        max_diff = float(np.abs(expected - actual).max())
        ok = max_diff < 1e-4
        (logger.info if ok else logger.warning)(
            "ONNX validation %s (max diff %.3e)", "passed" if ok else "FAILED", max_diff
        )
        return {"passed": ok, "max_diff": max_diff}

    def quantize(self, onnx_path: Optional[str] = None,
                 output_path: Optional[str] = None, ctx=None) -> dict:
        """Dynamic INT8 quantization -- smaller and faster on CPU.

        Optional: check the accuracy of the quantized model before switching
        the detector to it.
        """
        from onnxruntime.quantization import QuantType, quantize_dynamic

        onnx_path = onnx_path or str(self.models_dir / "wake_word.onnx")
        output_path = output_path or str(self.models_dir / "wake_word.int8.onnx")

        if ctx:
            ctx.log("Quantizing to INT8")
        quantize_dynamic(onnx_path, output_path, weight_type=QuantType.QUInt8)

        sidecar = Path(onnx_path).with_suffix(".frontend.json")
        if sidecar.exists():
            save_frontend_spec(
                json.loads(sidecar.read_text(encoding="utf-8")),
                Path(output_path).with_suffix(".frontend.json"),
            )

        before = os.path.getsize(onnx_path) / 1024
        after = os.path.getsize(output_path) / 1024
        if ctx:
            ctx.log(f"INT8 model {after:.0f} KB (was {before:.0f} KB)")
        return {"path": output_path, "size_kb": after, "original_size_kb": before}

    @staticmethod
    def get_model_info(onnx_path: str) -> dict:
        import onnxruntime as ort

        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        meta = session.get_modelmeta().custom_metadata_map or {}
        return {
            "path": onnx_path,
            "inputs": [
                {"name": i.name, "shape": i.shape, "type": i.type}
                for i in session.get_inputs()
            ],
            "outputs": [
                {"name": o.name, "shape": o.shape, "type": o.type}
                for o in session.get_outputs()
            ],
            "file_size_kb": round(os.path.getsize(onnx_path) / 1024, 1),
            "metadata": meta,
        }
