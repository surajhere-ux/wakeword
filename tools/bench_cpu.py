"""Measure the detector's real CPU cost.

The microphone is replaced by a synthetic stream so runs are repeatable, but
the **80 ms frame gap is preserved**. That idle time is not a detail: ONNX
Runtime's default thread pool spin-waits between inferences, so a loop that
never idles hides the single largest cost. Running flat out, the two
configurations look 8x apart; at the real duty cycle they are ~68x apart.

Usage:
    python tools/bench_cpu.py [--seconds 20] [--compare] [--flat-out]
                              [--provider cpu|cuda|directml|config]

``--compare`` also benchmarks the original configuration (ONNX Runtime
defaults + full-window librosa mel) so the improvement is measured, not
assumed.

``--provider`` defaults to ``config``, so the figure reflects what the
detector is actually set to run on rather than an assumption about it.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.feature_extractor import StreamingFeatureExtractor  # noqa: E402
from engine.vad import VoiceGate  # noqa: E402
from utils.audio_utils import (  # noqa: E402
    FRONTEND_V1,
    FRONTEND_V2,
    load_config,
    load_frontend_spec,
)

SR = 16000
CHUNK = 1280  # 80 ms


def synthetic_stream(seconds: float, seed: int = 0):
    """Music-like audio: broadband, always above the VAD floor."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    tone = sum(np.sin(2 * np.pi * f * t) for f in (110, 220, 330, 660, 1320)) / 5
    beat = 0.6 + 0.4 * np.sin(2 * np.pi * 2.0 * t)
    audio = (0.25 * tone * beat + rng.normal(0, 0.02, n)).astype(np.float32)
    for i in range(0, n - CHUNK, CHUNK):
        yield audio[i:i + CHUNK]


def resolve_providers(choice: str) -> list[str]:
    """Provider list for a config-style choice, falling back to CPU."""
    if choice == "cpu":
        return ["CPUExecutionProvider"]

    from utils.gpu import register_cuda_libraries

    register_cuda_libraries()
    available = set(ort.get_available_providers())
    wanted = {"cuda": "CUDAExecutionProvider", "directml": "DmlExecutionProvider"}.get(choice)
    if wanted and wanted in available:
        return [wanted, "CPUExecutionProvider"]
    if choice == "auto":
        for name in ("CUDAExecutionProvider", "DmlExecutionProvider"):
            if name in available:
                return [name, "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def make_session(model_path: str, optimized: bool,
                 providers: list[str] | None = None) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    if optimized:
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    # else: ORT defaults -- one intra-op thread per core, spin-wait enabled
    return ort.InferenceSession(model_path, sess_options=opts,
                                providers=providers or ["CPUExecutionProvider"])


def run(label: str, model_path: str, spec: dict, optimized: bool,
        seconds: float, use_vad: bool, realtime: bool = True,
        providers: list[str] | None = None) -> dict:
    session = make_session(model_path, optimized, providers)
    input_name = session.get_inputs()[0].name
    extractor = StreamingFeatureExtractor(spec=spec)
    gate = VoiceGate({"vad": {"enabled": use_vad, "min_rms_dbfs": -55.0}}, SR)

    proc = psutil.Process()
    n_cores = psutil.cpu_count(logical=True)

    # Warm up so JIT/alloc costs do not land in the measurement.
    for chunk in synthetic_stream(2.0):
        extractor.push_audio(chunk)
        session.run(None, {input_name: extractor.get_features()[np.newaxis, ...]})

    proc.cpu_percent(interval=None)
    t0 = time.perf_counter()
    cpu_t0 = sum(proc.cpu_times()[:2])

    frames = inferences = 0
    infer_ms = 0.0
    feature_ms = 0.0

    frame_period = CHUNK / SR
    next_frame = time.perf_counter()

    for chunk in synthetic_stream(seconds, seed=1):
        frames += 1

        # Preserve the real frame gap. Without it, a spin-waiting thread pool
        # has no idle time to waste and the measurement understates it badly.
        if realtime:
            next_frame += frame_period
            delay = next_frame - time.perf_counter()
            if delay > 0:
                time.sleep(delay)

        if not gate.accept(chunk):
            continue

        # Timed separately: feature extraction and inference are tuned by
        # different knobs, and lumping them together hides which one costs.
        t = time.perf_counter()
        extractor.push_audio(chunk)
        if not extractor.is_buffer_full:
            feature_ms += (time.perf_counter() - t) * 1000
            continue
        features = extractor.get_features()[np.newaxis, ...]
        feature_ms += (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        session.run(None, {input_name: features})
        infer_ms += (time.perf_counter() - t) * 1000
        inferences += 1

    wall = time.perf_counter() - t0
    cpu_used = sum(proc.cpu_times()[:2]) - cpu_t0

    # CPU seconds burned per second of audio processed. At the real duty cycle
    # wall time and audio time are the same, which is the point.
    audio_seconds = frames * CHUNK / SR
    core_pct = 100.0 * cpu_used / (wall if realtime else audio_seconds)

    return {
        "label": label,
        "cpu_percent_of_one_core": round(core_pct, 2),
        "cpu_percent_of_machine": round(core_pct / n_cores, 2),
        "inference_ms_avg": round(infer_ms / inferences, 3) if inferences else 0.0,
        "feature_ms_avg": round(feature_ms / max(frames, 1), 3),
        "inferences": inferences,
        "frames": frames,
        "audio_seconds": round(audio_seconds, 1),
        "wall_seconds": round(wall, 1),
        "realtime_factor": round(audio_seconds / wall, 1) if wall else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--model", default=None)
    parser.add_argument("--compare", action="store_true",
                        help="Also benchmark the original configuration")
    parser.add_argument("--flat-out", action="store_true",
                        help="Process without the 80ms frame gap (understates "
                             "spin-wait cost; useful only for raw throughput)")
    parser.add_argument("--provider", default="config",
                        choices=("config", "cpu", "cuda", "directml", "auto"),
                        help="Execution provider to measure (default: whatever "
                             "config.yaml is set to)")
    args = parser.parse_args()
    realtime = not args.flat_out

    config = load_config("config.yaml")
    model_path = args.model or str(
        Path(config["paths"]["models_dir"]) / "wake_word.onnx"
    )
    if not Path(model_path).exists():
        raise SystemExit(f"No model at {model_path}")

    spec = load_frontend_spec(Path(model_path).with_suffix(".frontend.json")) or FRONTEND_V1

    choice = args.provider
    if choice == "config":
        choice = str(config.get("runtime", {}).get("provider", "cpu")).lower()
    providers = resolve_providers(choice)
    fell_back = choice != "cpu" and providers[0] == "CPUExecutionProvider"

    print(f"model      : {model_path}")
    print(f"cores      : {psutil.cpu_count(logical=True)} logical")
    print(f"front-end  : v{spec.get('version')} ({spec.get('normalization')})")
    print(f"provider   : {providers[0]}"
          + (f"  (asked for {choice}; it did not load)" if fell_back else ""))
    print(f"duration   : {args.seconds}s of synthetic music-like audio")
    print(f"pacing     : {'real time (80ms frame gap)' if realtime else 'flat out'}\n")

    runs = []
    if args.compare:
        # The "before" case is the original configuration, which was CPU-only.
        runs.append(run("BEFORE  ORT defaults + full-window mel, no VAD",
                        model_path, FRONTEND_V1, optimized=False,
                        seconds=args.seconds, use_vad=False, realtime=realtime,
                        providers=["CPUExecutionProvider"]))
        runs.append(run("AFTER   1 thread, no spin, incremental mel + VAD",
                        model_path, spec, optimized=True,
                        seconds=args.seconds, use_vad=True, realtime=realtime,
                        providers=providers))
        if providers[0] != "CPUExecutionProvider":
            runs.append(run("AFTER   same, forced onto the CPU",
                            model_path, spec, optimized=True,
                            seconds=args.seconds, use_vad=True, realtime=realtime,
                            providers=["CPUExecutionProvider"]))
    else:
        runs.append(run("AFTER   1 thread, no spin, incremental mel + VAD",
                        model_path, spec, optimized=True,
                        seconds=args.seconds, use_vad=True, realtime=realtime,
                        providers=providers))

    width = max(len(r["label"]) for r in runs)
    header = (f"{'configuration'.ljust(width)}   {'% 1 core':>9} {'% machine':>10} "
              f"{'feat ms':>8} {'infer ms':>9}")
    print(header)
    print("-" * len(header))
    for r in runs:
        print(f"{r['label'].ljust(width)}   {r['cpu_percent_of_one_core']:>9} "
              f"{r['cpu_percent_of_machine']:>10} {r['feature_ms_avg']:>8} "
              f"{r['inference_ms_avg']:>9}")

    if len(runs) > 1:
        # Against the configuration actually in use (runs[1]). A forced-CPU row
        # is a reference point, not the result.
        before, after = runs[0], runs[1]
        if after["cpu_percent_of_one_core"] > 0:
            ratio = before["cpu_percent_of_one_core"] / after["cpu_percent_of_one_core"]
            print(
                f"\nCPU reduction: {ratio:.1f}x  "
                f"({before['cpu_percent_of_one_core']}% -> "
                f"{after['cpu_percent_of_one_core']}% of one core, "
                f"{before['cpu_percent_of_machine']}% -> "
                f"{after['cpu_percent_of_machine']}% of this machine)"
            )
        # The "before" figure is spin-wait CPU, so it depends on how busy the
        # machine already is. On an otherwise idle machine it measures far
        # higher than it does under load; treat it as a floor, not a ceiling.
        print("Note: the BEFORE figure is spin-wait time and varies with system "
              "load - it measures higher on an idle machine.")


if __name__ == "__main__":
    main()
