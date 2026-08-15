"""Pepper — wake word detector.

Everything here is also available from the web interface (`python main.py ui`),
which is the intended way to use the project. The CLI exists for headless
deployment and scripting.
"""

from __future__ import annotations

# Must run before NumPy is imported anywhere: the BLAS reads its thread count
# at load time, and multi-threading these small matrices makes them ~6x slower.
from utils.runtime import configure_threads

configure_threads(1)

import argparse  # noqa: E402
import asyncio  # noqa: E402
import sys  # noqa: E402

from utils.logger import get_logger, setup_logger  # noqa: E402

logger = get_logger("main")


def run_ui(args) -> None:
    """Web interface + detector."""
    from dashboard.app import run_dashboard

    run_dashboard(
        args.config,
        model_path=args.model,
        autostart=args.listen,
        open_browser=args.open,
    )


def run_detect(args) -> None:
    """Headless detection. No web server, no dashboard, minimum CPU."""
    from engine.detector import WakeWordDetector

    detector = WakeWordDetector(args.config, model_path=args.model,
                                deploy_mode=args.deploy)
    detector.run_cli()


def run_generate(args) -> None:
    """Synthesize speech and build the dataset."""
    from data_generator.dataset_builder import DatasetBuilder
    from data_store import ClipRepository

    builder = DatasetBuilder(args.config, repo=ClipRepository())
    if args.dataset_only:
        builder.build(_console_ctx())
    else:
        asyncio.run(builder.build_full_dataset(_console_ctx()))


def run_train(args) -> None:
    from model.trainer import WakeWordTrainer

    result = WakeWordTrainer(args.config).train(_console_ctx())
    evaluation = result.get("evaluation", {})
    logger.info(
        "Done. AUC %s | precision %s | recall %s | threshold %s",
        evaluation.get("auc"), evaluation.get("precision"),
        evaluation.get("recall"), evaluation.get("threshold"),
    )


def run_export(args) -> None:
    from model.exporter import ModelExporter

    info = ModelExporter(args.config).export_to_onnx(ctx=_console_ctx())
    logger.info("Exported %s (%.0f KB)", info["path"], info["file_size_kb"])


def run_evaluate(args) -> None:
    """Replay labelled clips through the real pipeline: false accepts per hour."""
    from data_store import ClipRepository
    from model.eval import evaluate_model
    from utils.audio_utils import load_config

    config = load_config(args.config)
    model = args.model or f"{config['paths']['models_dir']}/wake_word.onnx"
    result = evaluate_model(model, ClipRepository(), args.config, _console_ctx())

    if "error" in result:
        logger.error(result["error"])
        return

    logger.info("")
    logger.info("  threshold   recall   false accepts/hour")
    for row in result["sweep"]:
        marker = " <- recommended" if row["threshold"] == result["recommended_threshold"] else ""
        logger.info(
            "     %.2f      %-7s  %s%s",
            row["threshold"], row["recall"], row["false_accepts_per_hour"], marker,
        )


def run_collector(args) -> None:
    """Run the contributor recorder (what a friend runs)."""
    from sharing.collector_app import main as collector_main

    argv = ["--port", str(args.port)]
    if args.no_https:
        argv.append("--no-https")
    collector_main(argv)


def run_build_collector(args) -> None:
    from sharing.build_exe import build_collector
    from utils.audio_utils import load_config

    config = load_config(args.config)
    result = build_collector(
        ctx=_console_ctx(), wake_word=config["wake_word"]["phrase"]
    )
    logger.info("")
    for i, step in enumerate(result["instructions"], 1):
        logger.info("  %d. %s", i, step)


def run_bench(args) -> None:
    from tools.bench_cpu import main as bench_main

    sys.argv = ["bench_cpu.py", "--seconds", str(args.seconds)]
    if args.compare:
        sys.argv.append("--compare")
    bench_main()


class _console_ctx:
    """Minimal JobContext stand-in so pipeline code works from the CLI too."""

    cancelled = False

    def log(self, message: str) -> None:
        logger.info(message)

    def progress(self, fraction: float, step: str = "", message: str = "") -> None:
        if message:
            logger.info("[%3d%%] %s", int(fraction * 100), message)

    def metric(self, series: str, value) -> None:
        pass

    def set_metrics(self, series: str, values) -> None:
        pass

    def check_cancelled(self) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="pepper", description="Pepper — wake word detector"
    )
    parser.add_argument("-c", "--config", default="config.yaml")
    parser.add_argument("-v", "--verbose", action="store_true")

    sub = parser.add_subparsers(dest="command", required=True)

    ui = sub.add_parser("ui", help="Web interface (recommended)")
    ui.add_argument("--model", default=None)
    # The microphone stays off until asked for. --no-listen is kept because it
    # was the old flag and is now simply the default.
    ui.add_argument("--listen", action="store_true",
                    help="Start detecting straight away instead of waiting for Start")
    ui.add_argument("--no-listen", action="store_true", help=argparse.SUPPRESS)
    ui.add_argument("--open", action="store_true", help="Open a browser window")
    ui.set_defaults(func=run_ui)

    detect = sub.add_parser("detect", help="Headless detection")
    detect.add_argument("--model", default=None)
    detect.add_argument("--deploy", action="store_true",
                        help="Deploy mode: no capture, no telemetry, minimum CPU")
    detect.set_defaults(func=run_detect)

    generate = sub.add_parser("generate", help="Synthesize speech and build the dataset")
    generate.add_argument("--dataset-only", action="store_true",
                          help="Skip TTS; rebuild features from existing audio")
    generate.set_defaults(func=run_generate)

    sub.add_parser("train", help="Train the model").set_defaults(func=run_train)
    sub.add_parser("export", help="Export to ONNX").set_defaults(func=run_export)

    evaluate = sub.add_parser("evaluate", help="Measure false accepts per hour")
    evaluate.add_argument("--model", default=None)
    evaluate.set_defaults(func=run_evaluate)

    collector = sub.add_parser("collector", help="Run the contributor recorder")
    collector.add_argument("--port", type=int, default=8443)
    collector.add_argument("--no-https", action="store_true")
    collector.set_defaults(func=run_collector)

    sub.add_parser(
        "build-collector", help="Package the contributor recorder as an executable"
    ).set_defaults(func=run_build_collector)

    bench = sub.add_parser("bench", help="Measure detector CPU usage")
    bench.add_argument("--seconds", type=float, default=20.0)
    bench.add_argument("--compare", action="store_true")
    bench.set_defaults(func=run_bench)

    args = parser.parse_args()
    setup_logger(level=10 if args.verbose else 20)

    try:
        args.func(args)
    except KeyboardInterrupt:
        logger.info("Interrupted")
        sys.exit(0)
    except Exception as exc:
        logger.exception("Failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
