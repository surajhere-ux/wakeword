"""
Model exporter — converts trained PyTorch model to ONNX format
for fast, lightweight inference via onnxruntime.
"""

import os
import json
import numpy as np
import torch
from pathlib import Path

from model.architecture import build_crnn_attention_model
from utils.audio_utils import load_config
from utils.logger import get_logger

logger = get_logger("model.exporter")

class ModelExporter:
    """Exports trained PyTorch models to ONNX for production inference."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self.config_path = config_path
        self.models_dir = Path(self.config["paths"]["models_dir"])

    def export_to_onnx(self, model_path: str = None, output_path: str = None) -> str:
        if model_path is None:
            model_path = str(self.models_dir / "best_model.pt")
        if output_path is None:
            output_path = str(self.models_dir / "wake_word.onnx")
            
        logger.info(f"Loading PyTorch model from {model_path}")
        
        model = build_crnn_attention_model(self.config_path)
        model.load_state_dict(torch.load(model_path, weights_only=True, map_location='cpu'))
        model.eval()
        
        # PyTorch takes (B, 151, 80, 1) to perfectly match TF input shape expectations in detector
        dummy_input = torch.randn(1, 151, 80, 1, dtype=torch.float32)
        
        logger.info(f"Converting to ONNX with input shape: {dummy_input.shape}")
        
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=13,
            do_constant_folding=True,
            input_names=['mel_input'],
            output_names=['output'],
            dynamic_axes={'mel_input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
        )
        
        logger.info(f"ONNX model saved to {output_path}")
        
        self._validate_onnx(model, output_path, dummy_input)
        
        return output_path

    def _validate_onnx(self, pt_model, onnx_path: str, dummy_input: torch.Tensor):
        import onnxruntime as ort
        logger.info("Validating ONNX model against PyTorch model...")
        
        pt_pred = pt_model(dummy_input).detach().numpy().flatten()
        
        sess = ort.InferenceSession(onnx_path)
        input_name = sess.get_inputs()[0].name
        onnx_pred = sess.run(None, {input_name: dummy_input.numpy()})[0].flatten()
        
        max_diff = np.abs(pt_pred - onnx_pred).max()
        logger.info(f"Max difference PyTorch vs ONNX: {max_diff:.8f}")
        
        if max_diff < 1e-4:
            logger.info(" ONNX validation passed")
        else:
            logger.warning(f" ONNX validation: max diff = {max_diff:.6f} (may be acceptable)")

    def get_model_info(self, onnx_path: str = None) -> dict:
        import onnxruntime as ort
        if onnx_path is None:
            onnx_path = str(self.models_dir / "wake_word.onnx")
            
        sess = ort.InferenceSession(onnx_path)
        
        info = {
            "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()],
            "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()],
            "file_size_kb": os.path.getsize(onnx_path) / 1024,
        }
        return info
