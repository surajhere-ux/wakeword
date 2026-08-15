"""
CLI Entry Point for the Wake Word Detector.
Provides subcommands for generating data, training, exporting, and running the detector.
"""

import argparse
import sys
import asyncio
from pathlib import Path

from utils.logger import get_logger, setup_logger

logger = get_logger("main")


def run_generate(args):
    """Run the synthetic data generation pipeline."""
    from data_generator.dataset_builder import DatasetBuilder
    
    logger.info("Initializing dataset builder...")
    builder = DatasetBuilder(args.config)
    
    # Run async pipeline
    asyncio.run(builder.build_full_dataset())


def run_train(args):
    """Train the CRNN model."""
    from model.trainer import WakeWordTrainer
    
    trainer = WakeWordTrainer(args.config)
    trainer.train()


def run_export(args):
    """Export the trained model to ONNX."""
    from model.exporter import ModelExporter
    
    exporter = ModelExporter(args.config)
    exporter.export_to_onnx()


def run_detect(args):
    """Run the real-time detector in CLI mode."""
    from engine.detector import WakeWordDetector
    
    detector = WakeWordDetector(args.config)
    detector.run_cli()


def run_dashboard(args):
    """Run the real-time detector with the web dashboard."""
    from dashboard.app import run_dashboard as start_dashboard
    
    start_dashboard(args.config)


def run_test(args):
    """Run evaluation on the test set."""
    from model.trainer import WakeWordTrainer
    import tensorflow as tf
    
    trainer = WakeWordTrainer(args.config)
    trainer.load_data()
    
    models_dir = Path(trainer.config["paths"]["models_dir"])
    model_path = models_dir / "best_model.keras"
    
    if not model_path.exists():
        logger.error(f"Model not found at {model_path}. Please train first.")
        sys.exit(1)
        
    logger.info(f"Loading model {model_path}")
    from model.attention import AttentionLayer
    model = tf.keras.models.load_model(model_path, custom_objects={"AttentionLayer": AttentionLayer})
    
    trainer._evaluate(model)
    trainer._plot_roc_curve(model)
    trainer._plot_confusion_matrix(model)


def main():
    parser = argparse.ArgumentParser(description="Pepper — Advanced Wake Word Detector")
    parser.add_argument("-c", "--config", type=str, default="config.yaml", help="Path to config file")
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    subparsers.required = True
    
    # Generate
    parser_gen = subparsers.add_parser("generate", help="Generate synthetic training data")
    parser_gen.set_defaults(func=run_generate)
    
    # Train
    parser_train = subparsers.add_parser("train", help="Train the CRNN model")
    parser_train.set_defaults(func=run_train)
    
    # Export
    parser_export = subparsers.add_parser("export", help="Export model to ONNX format")
    parser_export.set_defaults(func=run_export)
    
    # Detect (CLI)
    parser_detect = subparsers.add_parser("detect", help="Run real-time detection in CLI")
    parser_detect.set_defaults(func=run_detect)
    
    # Dashboard
    parser_dash = subparsers.add_parser("dashboard", help="Run detection with web dashboard")
    parser_dash.set_defaults(func=run_dashboard)
    
    # Test
    parser_test = subparsers.add_parser("test", help="Evaluate model on test dataset")
    parser_test.set_defaults(func=run_test)
    
    args = parser.parse_args()
    
    # Setup global logger
    setup_logger(level=10 if getattr(args, "debug", False) else 20)
    
    try:
        args.func(args)
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user. Exiting.")
        sys.exit(0)
    except Exception as e:
        logger.exception(f"Unhandled exception: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
