"""Dataset building, training, export -- all as cancellable background jobs."""

from __future__ import annotations

import asyncio
import json

import torch
from flask import Blueprint, jsonify, request

from dashboard.state import get_state
from utils.logger import get_logger

logger = get_logger("api.train")

bp = Blueprint("train", __name__, url_prefix="/api/train")


def _register_handlers(state) -> None:
    runner = state.runner
    if getattr(runner, "_wake_handlers_registered", False):
        return

    def build_dataset(ctx):
        from data_generator.dataset_builder import DatasetBuilder

        builder = DatasetBuilder(state.config_path, repo=state.repo)
        return builder.build(ctx)

    def synthesize(ctx):
        from data_generator.dataset_builder import DatasetBuilder

        builder = DatasetBuilder(state.config_path, repo=state.repo)
        ctx.progress(0.05, "synthesis", "Generating speech with TTS voices")
        synth = asyncio.run(builder.synthesize(ctx))
        ctx.progress(0.45, "dataset", "Building the dataset")
        dataset = builder.build(ctx)
        return {"synthesis": synth, "dataset": dataset}

    def train_model(ctx):
        from model.trainer import WakeWordTrainer

        was_running = state.has_detector and state.detector._running
        if was_running:
            ctx.log("Stopping the detector to free the GPU and microphone")
            state.detector.stop()

        try:
            trainer = WakeWordTrainer(state.config_path)
            result = trainer.train(ctx)

            ctx.progress(0.96, "export", "Exporting to ONNX")
            export = _export(ctx, state)
            result["export"] = export

            ctx.progress(0.99, "registry", "Registering the new model version")
            from model.registry import ModelRegistry

            registry = ModelRegistry(state.config_path)
            dataset_info = {}
            info_path = state.data_dir / "processed" / "dataset_info.json"
            if info_path.exists():
                dataset_info = json.loads(info_path.read_text(encoding="utf-8"))

            params = ctx._job.params
            entry = registry.add(
                export["path"],
                name=(params.get("name") or "").strip()[:60] or None,
                metrics=result.get("evaluation", {}),
                dataset_info=dataset_info.get("splits", {}),
                notes=params.get("notes", ""),
            )
            result["registry_entry"] = entry
            ctx.log(
                f"Saved as version {entry['id']}. Activate it on the Models "
                f"page once you are happy with it."
            )
            return result
        finally:
            if was_running:
                try:
                    state.detector.start()
                except Exception as exc:
                    ctx.log(f"Could not restart the detector: {exc}")

    def _export(ctx, state):
        from model.exporter import ModelExporter

        return ModelExporter(state.config_path).export_to_onnx(ctx=ctx)

    def export_only(ctx):
        return _export(ctx, state)

    def evaluate_realworld(ctx):
        from model.eval import evaluate_model

        model_path = ctx._job.params.get("model_path") or str(
            state.models_dir / "wake_word.onnx"
        )
        return evaluate_model(model_path, state.repo, state.config_path, ctx)

    runner.register("dataset", build_dataset)
    runner.register("synthesize", synthesize)
    runner.register("train", train_model)
    runner.register("export", export_only)
    runner.register("evaluate", evaluate_realworld)
    runner._wake_handlers_registered = True


@bp.before_app_request
def ensure_handlers():
    try:
        _register_handlers(get_state())
    except RuntimeError:
        pass


@bp.get("/environment")
def environment():
    """What hardware training will actually use."""
    cuda = torch.cuda.is_available()
    info = {
        "torch_version": torch.__version__,
        "cuda_available": cuda,
        "device": "cuda" if cuda else "cpu",
        "amp_enabled": cuda and bool(get_state().config["training"].get("use_amp", True)),
    }
    if cuda:
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu_name=props.name,
            gpu_memory_gb=round(props.total_memory / 1024 ** 3, 1),
            gpu_capability=f"{props.major}.{props.minor}",
        )
    return jsonify(info)


@bp.get("/dataset-info")
def dataset_info():
    state = get_state()
    path = state.data_dir / "processed" / "dataset_info.json"
    if not path.exists():
        return jsonify({"exists": False})
    data = json.loads(path.read_text(encoding="utf-8"))
    data["exists"] = True
    return jsonify(data)


@bp.get("/noise")
def noise_stats():
    from data_generator.noise_corpus import NoiseCorpus

    state = get_state()
    corpus = NoiseCorpus(
        state.config["data_generation"]["background_noise"].get("noise_dir", "data/noise"),
        state.config["audio"]["sample_rate"],
    )
    return jsonify(corpus.stats())


@bp.post("/noise/import")
def noise_import():
    """Point the noise corpus at music/TV files already on disk."""
    from data_generator.noise_corpus import NoiseCorpus

    body = request.get_json(silent=True) or {}
    paths = body.get("paths") or []
    if not paths:
        return jsonify({"error": "paths is required"}), 400

    state = get_state()
    corpus = NoiseCorpus(
        state.config["data_generation"]["background_noise"].get("noise_dir", "data/noise"),
        state.config["audio"]["sample_rate"],
    )
    result = corpus.add_files(paths)
    result["stats"] = corpus.stats()
    return jsonify(result)


@bp.post("/<job_type>")
def submit(job_type: str):
    titles = {
        "dataset": "Build dataset",
        "synthesize": "Generate speech + build dataset",
        "train": "Train model",
        "export": "Export to ONNX",
        "evaluate": "Real-world evaluation",
    }
    if job_type not in titles:
        return jsonify({"error": f"unknown job type {job_type!r}"}), 404

    state = get_state()
    _register_handlers(state)

    params = request.get_json(silent=True) or {}
    if params.get("config"):
        state.update_config(params["config"])

    job = state.runner.submit(job_type, titles[job_type], params)
    return jsonify(job.to_dict())


@bp.get("/jobs")
def jobs():
    return jsonify({"jobs": get_state().runner.list_jobs(limit=25)})


@bp.get("/jobs/<job_id>")
def job(job_id: str):
    found = get_state().runner.get(job_id)
    return (jsonify(found.to_dict()), 200) if found else (jsonify({"error": "not found"}), 404)


@bp.post("/jobs/<job_id>/cancel")
def cancel(job_id: str):
    ok = get_state().runner.cancel(job_id)
    return jsonify({"cancelled": ok})
