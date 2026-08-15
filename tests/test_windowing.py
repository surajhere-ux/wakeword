"""Choosing which 1.5 s of a recording is used.

Every real recording is longer than the model's window, so one has to be
chosen. Getting it wrong on a positive does not merely waste the clip -- it
turns it into a positive containing no wake word, which teaches the model that
ordinary room noise *is* the wake word. That is the failure this project
already suffered once, from a different cause.
"""

from __future__ import annotations

import numpy as np

from data_generator.windowing import (
    CONFIDENT_ENOUGH,
    WakeWordLocator,
    energy_offset,
    negative_windows,
)

SR = 16000
WINDOW = 24512  # 1.53 s at 16 kHz


# ---------------------------------------------------------------------------
# Negative tiling
# ---------------------------------------------------------------------------


def test_a_clip_shorter_than_the_window_yields_one_offset():
    assert negative_windows(WINDOW // 2, WINDOW) == [0]
    assert negative_windows(WINDOW, WINDOW) == [0]


def test_tiling_covers_the_whole_clip_including_the_tail():
    """Cropping to the first 1.5 s threw away most of every negative."""
    n = SR * 6
    offsets = negative_windows(n, WINDOW, max_windows=16)

    assert offsets[0] == 0
    # The last window must reach the end, or the final seconds are never seen.
    assert offsets[-1] + WINDOW == n
    assert len(offsets) > 1

    covered = np.zeros(n, dtype=bool)
    for offset in offsets:
        covered[offset:offset + WINDOW] = True
    assert covered.all(), "part of the clip is never used"


def test_windows_overlap_so_nothing_straddles_a_boundary():
    offsets = negative_windows(SR * 6, WINDOW, max_windows=16)
    gaps = np.diff(offsets[:-1])
    assert (gaps < WINDOW).all(), "windows do not overlap"


def test_the_cap_spreads_across_the_clip_rather_than_truncating():
    """Taking the first N would bias every clip towards its opening seconds."""
    offsets = negative_windows(SR * 120, WINDOW, max_windows=5)
    assert len(offsets) <= 5
    assert offsets[0] == 0
    # Still reaches deep into the recording.
    assert offsets[-1] > SR * 100


# ---------------------------------------------------------------------------
# Energy fallback
# ---------------------------------------------------------------------------


def test_energy_offset_finds_the_loud_part():
    audio = np.zeros(SR * 5, dtype=np.float32)
    burst = int(SR * 2.5)
    audio[burst:burst + SR] = np.random.default_rng(0).normal(0, 0.3, SR)

    offset = energy_offset(audio, WINDOW)
    # The chosen window must actually contain the burst.
    assert offset <= burst <= offset + WINDOW


def test_energy_offset_is_zero_for_short_audio():
    assert energy_offset(np.zeros(WINDOW - 10, dtype=np.float32), WINDOW) == 0


# ---------------------------------------------------------------------------
# Model-guided location
# ---------------------------------------------------------------------------


def test_locator_without_a_model_falls_back_and_says_so(tmp_path):
    locator = WakeWordLocator(tmp_path / "nothing.onnx", {"sample_rate": SR}, SR)
    locator.n_samples = WINDOW

    audio = np.zeros(SR * 4, dtype=np.float32)
    audio[SR * 2:SR * 2 + SR] = 0.4

    result = locator.locate(audio)
    assert result["source"] == "energy"
    assert result["score"] is None
    # The fallback still has to land on the loud part.
    assert result["offset"] <= SR * 2 <= result["offset"] + WINDOW


def test_short_clips_need_no_choice(tmp_path):
    locator = WakeWordLocator(tmp_path / "nothing.onnx", {"sample_rate": SR}, SR)
    locator.n_samples = WINDOW

    result = locator.locate(np.zeros(WINDOW - 100, dtype=np.float32))
    assert result == {"offset": 0, "score": None, "source": "short"}


def test_an_unconvinced_model_falls_back_instead_of_guessing(monkeypatch, tmp_path):
    """A silent argmax over uniformly low scores is how a mislabelled clip
    becomes a confident positive containing no wake word. If the model cannot
    find it, say so rather than picking the least-bad offset."""
    locator = WakeWordLocator(tmp_path / "fake.onnx", {"sample_rate": SR}, SR)
    locator.n_samples = WINDOW
    monkeypatch.setattr(type(locator), "available", property(lambda self: True))

    # Loud noise early. The model, however, recognises nothing anywhere.
    audio = np.zeros(SR * 6, dtype=np.float32)
    audio[0:SR] = 0.9

    calls = {"n": 0}

    def fake_score(window):
        calls["n"] += 1
        return 0.0

    monkeypatch.setattr(locator, "_score", fake_score)
    result = locator.locate(audio)

    # Every candidate offset was scored...
    assert calls["n"] > 1
    # ...and because nothing scored above the floor, it fell back honestly
    # rather than picking an arbitrary argmax.
    assert result["source"] == "energy"
    assert result["score"] is not None
    assert result["score"] < CONFIDENT_ENOUGH


def test_locator_picks_the_argmax_when_confident(monkeypatch, tmp_path):
    locator = WakeWordLocator(tmp_path / "fake.onnx", {"sample_rate": SR}, SR)
    locator.n_samples = WINDOW
    monkeypatch.setattr(type(locator), "available", property(lambda self: True))

    audio = np.zeros(SR * 6, dtype=np.float32)
    target = SR * 4
    audio[target:target + WINDOW] = 0.5

    monkeypatch.setattr(
        locator, "_score", lambda window: 0.99 if float(np.abs(window).max()) > 0.1 else 0.02
    )
    result = locator.locate(audio)

    assert result["source"] == "model"
    assert result["score"] >= CONFIDENT_ENOUGH
    # The window it chose must overlap the loud region.
    assert result["offset"] + WINDOW > target


# ---------------------------------------------------------------------------
# Integration with the dataset build
# ---------------------------------------------------------------------------


def test_positives_are_cropped_to_the_located_window(tmp_path, monkeypatch):
    """The whole point: a late wake word must survive the crop."""
    import shutil

    import soundfile as sf

    from data_generator.dataset_builder import DatasetBuilder, Source
    from data_store import ClipRepository

    root = tmp_path / "project"
    (root / "data" / "live" / "raw").mkdir(parents=True)
    (root / "models").mkdir()
    shutil.copy2("config.yaml", root / "config.yaml")
    monkeypatch.chdir(root)

    # A marker tone placed well past the first 1.5 seconds.
    audio = np.zeros(SR * 5, dtype=np.float32)
    marker = SR * 3
    audio[marker:marker + SR] = 0.7
    path = root / "data" / "live" / "raw" / "late.wav"
    sf.write(str(path), audio, SR, subtype="PCM_16")

    repo = ClipRepository(root / "data" / "live" / "metadata.db", wake_word="pepper")
    clip_id = repo.add_clip(audio_path=path, audio=audio, label="wake_word", sample_rate=SR)
    repo.set_window(clip_id, offset_s=marker / SR, source="manual")

    builder = DatasetBuilder("config.yaml", repo=repo)
    source = Source(path, 1, "live_me", kind="wav", offset=marker)
    loaded = builder._load_source_audio(source)

    assert loaded is not None
    assert float(np.abs(loaded).max()) > 0.5, (
        "the located window was dropped; the positive contains no wake word"
    )

    # And the old behaviour, for contrast: the first 1.5 s is silence.
    from_start = builder._load_source_audio(Source(path, 1, "live_me", kind="wav"))
    assert float(np.abs(from_start).max()) < 0.01
    repo.close()


def test_windows_of_one_recording_never_span_train_and_test(tmp_path, monkeypatch):
    """Overlapping halves of the same clip on both sides of a split is leakage.

    A negative now contributes several 50%-overlapping windows, so holding out
    individual windows would put nearly the same audio in train and test and
    make the test score look better than the detector is.
    """
    import shutil

    from data_generator.dataset_builder import DatasetBuilder, Source
    from data_store import ClipRepository

    root = tmp_path / "project"
    (root / "data" / "live" / "raw").mkdir(parents=True)
    (root / "models").mkdir()
    shutil.copy2("config.yaml", root / "config.yaml")
    monkeypatch.chdir(root)

    repo = ClipRepository(root / "data" / "live" / "metadata.db", wake_word="pepper")
    builder = DatasetBuilder("config.yaml", repo=repo)

    # 40 recordings, 4 overlapping windows each.
    sources = []
    for clip in range(40):
        for window in range(4):
            sources.append(
                Source(tmp_path / f"clip{clip}.wav", 0, "live_me", kind="wav",
                       offset=window * 1000)
            )

    splits = builder._holdout_live({"train": list(sources), "val": [], "test": []}, seed=7)

    train_files = {str(s.path) for s in splits["train"]}
    test_files = {str(s.path) for s in splits["test"]}
    val_files = {str(s.path) for s in splits["val"]}

    assert test_files, "nothing was held out"
    assert not (train_files & test_files), "a recording appears in both train and test"
    assert not (train_files & val_files), "a recording appears in both train and val"
    assert not (test_files & val_files)
    repo.close()
