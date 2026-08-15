"""Package the collector as a single executable.

Produces ``PepperCollector.exe``: a friend double-clicks it, a console window
shows a QR code and a LAN address, they open it on their phone, record the
guided prompts, and press Export to get a ``.pepperpack`` to send back.

PyTorch, ONNX Runtime and the training stack are all excluded -- the collector
only records -- which keeps the download around 40 MB instead of 2 GB.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from utils.logger import get_logger

logger = get_logger("sharing.build")

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist_exe"
BUILD_DIR = ROOT / "build" / "collector"
UI_DIST = ROOT / "dashboard" / "static" / "dist"
APP_NAME = "PepperCollector"

# Everything the collector never touches. Bundling these would multiply the
# download size for no benefit.
EXCLUDES = (
    "torch", "torchaudio", "torchvision", "onnxruntime", "onnx",
    "matplotlib", "sklearn", "scipy.ndimage", "pandas", "numba",
    "librosa", "audiomentations", "edge_tts", "IPython", "tkinter",
    "PyQt5", "PySide2", "notebook", "jupyter", "sounddevice",
)

# Only what collector_app.py actually reaches. `engine` used to be listed here
# and pulled in the detector, which imports onnxruntime -- a module this build
# deliberately excludes, so the executable failed at import time.
HIDDEN_IMPORTS = (
    "data_store", "data_store.prompts", "data_store.repository", "data_store.schema",
    "sharing.packager", "sharing.netinfo", "utils.runtime", "utils.logger",
    "soundfile", "qrcode", "qrcode.image.pil", "cryptography",
    "flask", "werkzeug", "jinja2", "click", "itsdangerous",
)


def collector_status() -> dict:
    """What the UI needs to know before offering a build."""
    built = sorted(DIST_DIR.glob(f"{APP_NAME}*"), key=lambda p: p.stat().st_mtime) \
        if DIST_DIR.exists() else []
    newest = built[-1] if built else None

    return {
        "pyinstaller_installed": _has_pyinstaller(),
        "ui_built": (UI_DIST / "index.html").exists(),
        "artifact": (
            {
                "name": newest.name,
                "size_mb": round(newest.stat().st_size / 1024 / 1024, 1),
                "built_at": newest.stat().st_mtime,
                "path": str(newest),
            }
            if newest else None
        ),
        "output_dir": str(DIST_DIR),
        "install_hint": "pip install pyinstaller",
    }


def _has_pyinstaller() -> bool:
    try:
        import PyInstaller  # noqa: F401

        return True
    except ImportError:
        return False


def build_collector(ctx=None, wake_word: str = "pepper", onefile: bool = True) -> dict:
    """Build the collector executable. Falls back to a portable ZIP."""
    if not (UI_DIST / "index.html").exists():
        raise RuntimeError(
            "The web interface has not been built. Run `npm install && npm run build` "
            "in the ui/ folder first — the collector serves the same interface."
        )

    DIST_DIR.mkdir(parents=True, exist_ok=True)

    # Bake the wake word in so the friend does not have to be told what to say.
    config_path = ROOT / "collector_config.json"
    config_path.write_text(
        json.dumps({"wake_word": wake_word, "built_at": time.time()}, indent=2),
        encoding="utf-8",
    )

    if not _has_pyinstaller():
        if ctx:
            ctx.log("PyInstaller is not installed — building a portable ZIP instead")
        return _build_zip(ctx, wake_word)

    if ctx:
        ctx.log(f"Building {APP_NAME}.exe for the wake word '{wake_word}'")
        ctx.progress(0.05, "prepare", "Preparing the build")

    separator = ";" if sys.platform == "win32" else ":"
    command = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean",
        "--name", APP_NAME,
        "--distpath", str(DIST_DIR),
        "--workpath", str(BUILD_DIR),
        "--specpath", str(BUILD_DIR),
        "--console",
        "--add-data", f"{UI_DIST}{separator}dashboard/static/dist",
        "--add-data", f"{config_path}{separator}.",
    ]
    if onefile:
        command.append("--onefile")
    for module in HIDDEN_IMPORTS:
        command += ["--hidden-import", module]
    for module in EXCLUDES:
        command += ["--exclude-module", module]
    command.append(str(ROOT / "sharing" / "collector_app.py"))

    if ctx:
        ctx.progress(0.15, "compiling", "Running PyInstaller (this takes a few minutes)")

    process = subprocess.Popen(
        command, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )

    tail: list[str] = []
    for line in process.stdout:
        line = line.rstrip()
        if not line:
            continue
        tail.append(line)
        if len(tail) > 40:
            tail.pop(0)
        if ctx and any(k in line for k in ("INFO:", "Building", "Analyzing", "ERROR")):
            ctx.progress(min(0.9, 0.15 + len(tail) * 0.01), "compiling", line[:110])
        if ctx:
            ctx.check_cancelled()

    process.wait()
    if process.returncode != 0:
        raise RuntimeError(
            "PyInstaller failed:\n" + "\n".join(tail[-15:])
        )

    suffix = ".exe" if sys.platform == "win32" else ""
    artifact = DIST_DIR / f"{APP_NAME}{suffix}"
    if not artifact.exists():
        raise RuntimeError(f"Build finished but {artifact} was not produced")

    size_mb = artifact.stat().st_size / 1024 / 1024

    if ctx:
        ctx.progress(0.95, "verifying", "Checking the executable runs")
    _verify(artifact, ctx)

    if ctx:
        ctx.log(f"Built {artifact.name} — {size_mb:.1f} MB")
        ctx.log("Send this single file to whoever is recording for you.")
        ctx.progress(1.0, "done", "Collector ready")

    return {
        "path": str(artifact),
        "name": artifact.name,
        "size_mb": round(size_mb, 1),
        "wake_word": wake_word,
        "kind": "exe",
        "instructions": _instructions(artifact.name),
    }


def _verify(artifact: Path, ctx=None, attempts: int = 3) -> None:
    """Run the built executable once and make sure it starts.

    A one-file build unpacks itself at every launch, and that can fail on a
    freshly written file -- typically because antivirus still has a DLL open,
    which surfaces as "decompression resulted in return code -1" and an
    immediate exit. Retried because it is genuinely transient; raised if it
    keeps happening, because the alternative is discovering it on somebody
    else's computer.
    """
    last = ""
    for attempt in range(attempts):
        if attempt:
            time.sleep(3)
        try:
            result = subprocess.run(
                [str(artifact), "--selftest"],
                cwd=str(artifact.parent), capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=180,
            )
        except subprocess.TimeoutExpired:
            last = "the executable did not respond within 3 minutes"
            continue

        if result.returncode == 0:
            if ctx and attempt:
                ctx.log(f"Started on attempt {attempt + 1} (the first launch failed)")
            return
        last = (result.stdout + result.stderr).strip().replace("\n", " ")[-300:]
        if ctx:
            ctx.log(f"Launch check failed, retrying: {last[:120]}")

    raise RuntimeError(
        f"{artifact.name} was built but does not start: {last}\n"
        "This is usually antivirus interfering with the packed file. Add the "
        "dist_exe folder to its exclusions, or use the portable ZIP instead."
    )


def _build_zip(ctx=None, wake_word: str = "pepper") -> dict:
    """Portable fallback: source + UI + a launcher script.

    Requires Python on the other machine, but needs no build toolchain here.
    """
    output = DIST_DIR / f"{APP_NAME}-portable.zip"
    include = ["sharing", "data_store", "dashboard/api", "utils", "engine"]

    if ctx:
        ctx.progress(0.2, "zipping", "Collecting files")

    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in include:
            base = ROOT / folder
            for path in base.rglob("*.py"):
                if "__pycache__" in path.parts:
                    continue
                archive.write(path, str(path.relative_to(ROOT)))

        for path in UI_DIST.rglob("*"):
            if path.is_file():
                archive.write(path, str(path.relative_to(ROOT)))

        archive.write(ROOT / "collector_config.json", "collector_config.json")
        archive.writestr("requirements.txt",
                         "flask\nsoundfile\nnumpy\nqrcode[pil]\ncryptography\n")
        archive.writestr("START_HERE.txt", _portable_readme(wake_word))
        archive.writestr(
            "run_collector.bat",
            "@echo off\r\n"
            "echo Installing what the collector needs (first run only)...\r\n"
            "python -m pip install -q -r requirements.txt\r\n"
            "python -m sharing.collector_app\r\n"
            "pause\r\n",
        )
        archive.writestr(
            "run_collector.sh",
            "#!/bin/sh\n"
            "python3 -m pip install -q -r requirements.txt\n"
            "python3 -m sharing.collector_app\n",
        )

    size_mb = output.stat().st_size / 1024 / 1024
    if ctx:
        ctx.log(f"Built {output.name} — {size_mb:.1f} MB (needs Python on the other PC)")
    return {
        "path": str(output),
        "name": output.name,
        "size_mb": round(size_mb, 1),
        "wake_word": wake_word,
        "kind": "zip",
        "instructions": _instructions(output.name, portable=True),
    }


def _portable_readme(wake_word: str) -> str:
    return f"""Voice recorder — helping train the wake word "{wake_word}"
{'=' * 62}

Thanks for helping out. This records short voice clips so a friend's voice
assistant learns to recognise the word "{wake_word}" -- and, just as
importantly, learns what is NOT it.

Nothing is uploaded anywhere. Everything stays on this computer until you
press "Send back", which makes one file for you to send however you like.


TO START
--------

  Windows : double-click  run_collector.bat
  Mac      : open a Terminal here and run  sh run_collector.sh
  Linux    : sh run_collector.sh

You need Python 3.9 or newer installed. The first run installs a few small
packages and takes a minute.

A window will open showing a QR code and a web address.


TO RECORD FROM YOUR PHONE
-------------------------

  1. Make sure your phone is on the same Wi-Fi as this computer.
  2. Scan the QR code with your phone's camera.
  3. Your browser will warn that the connection is "not private".
     Choose Advanced, then Proceed.

     This is expected. Phone browsers only allow microphone access over
     HTTPS, so the app makes its own certificate. It is generated on this
     computer and never leaves it.

  4. Work through the prompts. It takes about five minutes.


TO SEND YOUR RECORDINGS BACK
----------------------------

  1. Have a quick listen on the "Check" tab and delete anything where you
     coughed, got interrupted, or said the wrong thing. Bad clips hurt more
     than missing ones.
  2. Go to "Send back" and press the button.
  3. Send the .pepperpack file it makes to whoever asked you to do this.

Everything is saved in the "pepper-recordings" folder next to this file.
"""


def _instructions(name: str, portable: bool = False) -> list[str]:
    run = "Unzip it and run run_collector.bat" if portable else f"Double-click {name}"
    return [
        f"Send {name} to whoever is recording for you.",
        f"{run}. A window opens showing a QR code and a web address.",
        "They scan the QR with their phone (same Wi-Fi as their PC).",
        "The browser warns the certificate is untrusted: Advanced, then Proceed. "
        "This is expected: phone microphones only work over HTTPS.",
        "They work through the guided prompts, then press Export.",
        "They send you the .pepperpack file it produces.",
        "You drag that file onto the Import box on your Share page.",
    ]


def clean() -> None:
    shutil.rmtree(BUILD_DIR, ignore_errors=True)
    shutil.rmtree(DIST_DIR, ignore_errors=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wake-word", default="pepper")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if args.clean:
        clean()
    result = build_collector(wake_word=args.wake_word)
    print(json.dumps(result, indent=2))
