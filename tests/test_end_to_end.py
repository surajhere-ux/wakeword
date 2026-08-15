"""End-to-end checks over the HTTP API.

Covers the paths a user actually drives: recording a clip from a browser,
labelling it, exporting a pack, and importing that pack back in. Each test
runs against a throwaway project directory so the real data is never touched.
"""

from __future__ import annotations

import io
import json
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("flask")


@pytest.fixture()
def project(tmp_path, monkeypatch):
    """A minimal project rooted in a temp directory."""
    root = tmp_path / "project"
    root.mkdir()
    (root / "data" / "live" / "raw").mkdir(parents=True)
    (root / "models").mkdir()
    (root / "data" / "packs").mkdir(parents=True)

    source_config = Path(__file__).resolve().parent.parent / "config.yaml"
    shutil.copy2(source_config, root / "config.yaml")

    monkeypatch.chdir(root)
    return root


@pytest.fixture()
def client(project):
    import dashboard.state as state_module
    from dashboard.app import create_app

    state_module._STATE = None
    app, _socketio, state = create_app("config.yaml")
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client
    state.shutdown()


def wav_bytes(seconds: float = 1.0, freq: float = 440.0, seed: int = 0) -> bytes:
    """A deterministic 16 kHz mono WAV, as a browser would upload."""
    rng = np.random.default_rng(seed)
    n = int(16000 * seconds)
    t = np.arange(n) / 16000
    audio = 0.3 * np.sin(2 * np.pi * freq * t) + rng.normal(0, 0.01, n)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


def upload(client, *, label="wake_word", freq=440.0, seed=0, contributor="me", tags=""):
    return client.post(
        "/api/record/upload",
        data={
            "audio": (io.BytesIO(wav_bytes(1.5, freq, seed)), "take.wav"),
            "label": label,
            "tags": tags,
            "prompt": "Say: Pepper",
            "contributor": contributor,
            "session_id": "test",
        },
        content_type="multipart/form-data",
    )


# ---------------------------------------------------------------------------


def test_health_and_vocabulary(client):
    assert client.get("/api/health").get_json()["ok"] is True

    vocabulary = client.get("/api/data/vocabulary").get_json()
    assert "wake_word" in vocabulary["labels"]
    assert "hard_negative" in vocabulary["labels"]
    # Every label must carry an explanation, or reviewers guess again.
    for label in vocabulary["labels"]:
        assert vocabulary["label_help"][label]


def test_unmatched_api_path_is_404_not_the_spa(client):
    """The SPA fallback must not swallow API paths.

    The UI decides whether it is running inside the collector by probing
    /api/collector/info; if unknown API routes returned index.html, the studio
    would misidentify itself.
    """
    response = client.get("/api/collector/info")
    assert response.status_code == 404
    assert response.get_json()["error"]


def test_record_upload_and_label(client):
    response = upload(client)
    assert response.status_code == 200
    clip_id = response.get_json()["clip_id"]
    assert clip_id

    stats = client.get("/api/data/stats").get_json()
    assert stats["by_label"]["wake_word"] == 1

    assert client.post(
        f"/api/data/clips/{clip_id}/label", json={"label": "hard_negative"}
    ).status_code == 200
    assert client.get("/api/data/stats").get_json()["by_label"]["hard_negative"] == 1

    # Undo must restore the previous label, not merely clear it.
    assert client.post("/api/data/undo").get_json()["reverted"] == 1
    assert client.get("/api/data/stats").get_json()["by_label"]["wake_word"] == 1


def test_identical_audio_is_not_stored_twice(client):
    first = upload(client, seed=7, freq=300)
    second = upload(client, seed=7, freq=300)

    assert first.get_json()["clip_id"]
    assert second.get_json()["duplicate"] is True
    assert client.get("/api/data/stats").get_json()["total"] == 1


def test_invalid_label_is_rejected(client):
    clip_id = upload(client).get_json()["clip_id"]
    response = client.post(f"/api/data/clips/{clip_id}/label", json={"label": "banana"})
    assert response.status_code == 400


def test_waveform_and_audio_endpoints(client):
    clip_id = upload(client).get_json()["clip_id"]

    waveform = client.get(f"/api/data/waveform/{clip_id}?buckets=64").get_json()
    assert len(waveform["peaks"]) == 64
    assert 1.4 < waveform["duration_s"] < 1.6

    audio = client.get(f"/api/data/audio/{clip_id}")
    assert audio.status_code == 200
    assert audio.mimetype == "audio/wav"


def test_pack_round_trip(project, client):
    """Export a pack, wipe the database, re-import, and get the clips back."""
    from data_store import ClipRepository
    from sharing import export_pack, import_pack, inspect_pack

    for index in range(4):
        upload(
            client,
            label="wake_word" if index < 2 else "hard_negative",
            freq=300 + index * 90,
            seed=index,
        )

    repo = ClipRepository("data/live/metadata.db", wake_word="pepper")
    assert repo.stats()["total"] == 4

    pack_path = project / "data" / "packs" / "test.pepperpack"
    result = export_pack(repo, pack_path, contributor="alex", wake_word="pepper")
    assert result["clip_count"] == 4
    assert pack_path.exists()

    manifest = inspect_pack(pack_path)
    assert manifest["contributor"] == "alex"
    assert manifest["label_counts"]["wake_word"] == 2
    repo.close()

    # Import into a clean database, as the recipient would have.
    fresh = ClipRepository("data/live/received.db", wake_word="pepper")
    assert fresh.stats()["total"] == 0

    imported = import_pack(fresh, pack_path, dest_dir="data/imported")
    assert imported["added"] == 4
    assert imported["contributor"] == "alex"

    # Imported clips arrive unreviewed, with the sender's label kept as a note.
    stats = fresh.stats()
    assert stats["total"] == 4
    assert stats["by_label"]["unreviewed"] == 4
    assert "alex labelled this" in fresh.query(limit=1)["items"][0]["notes"]

    # Importing the same pack again must add nothing.
    again = import_pack(fresh, pack_path, dest_dir="data/imported")
    assert again["added"] == 0
    assert again["duplicates"] == 4
    fresh.close()


def test_pack_rejects_a_different_wake_word(project, client):
    from data_store import ClipRepository
    from sharing import PackError, export_pack, import_pack

    upload(client)
    repo = ClipRepository("data/live/metadata.db", wake_word="pepper")

    pack_path = project / "data" / "packs" / "other.pepperpack"
    export_pack(repo, pack_path, contributor="sam", wake_word="juniper")

    fresh = ClipRepository("data/live/received.db", wake_word="pepper")

    with pytest.raises(PackError, match="juniper"):
        import_pack(fresh, pack_path)

    # Forcing it through keeps the clips as negatives, which is the useful
    # outcome: they teach the model not to fire on somebody else's wake word.
    result = import_pack(fresh, pack_path, allow_wake_word_mismatch=True)
    assert result["added"] == 1
    assert fresh.query(limit=1)["items"][0]["label"] == "hard_negative"
    repo.close()
    fresh.close()


def test_settings_patch_and_wake_word_change(client):
    patched = client.patch("/api/settings", json={"wake_word": {"sensitivity": 0.42}})
    assert patched.status_code == 200
    assert patched.get_json()["config"]["wake_word"]["sensitivity"] == 0.42

    rejected = client.post("/api/settings/wake-word", json={"phrase": "x"})
    assert rejected.status_code == 400

    changed = client.post("/api/settings/wake-word", json={"phrase": "juniper"})
    assert changed.status_code == 200
    body = changed.get_json()
    assert body["phrase"] == "juniper"
    assert body["previous"] == "pepper"
    assert body["next_steps"]


def test_recording_templates_cover_the_music_failure(client):
    """The prompt set must include recording the wake word over music.

    That specific combination is what the first model never saw, and its
    absence is why music broke detection.
    """
    templates = client.get("/api/record/templates").get_json()["templates"]
    music = next(t for t in templates if t["id"] == "music")

    labels = {p["label"] for p in music["prompts"]}
    assert "background" in labels
    assert "wake_word" in labels

    over_music = [
        p for p in music["prompts"] if p["label"] == "wake_word" and "music" in p["tags"]
    ]
    assert over_music, "no prompt records the wake word over music"


def test_dataset_build_produces_usable_splits(project, client):
    """A build from only real clips must still yield trainable arrays."""
    from data_generator.dataset_builder import DatasetBuilder
    from data_store import ClipRepository

    for index in range(14):
        upload(
            client,
            label="wake_word" if index % 3 == 0 else "hard_negative",
            freq=200 + index * 40,
            seed=index + 20,
        )

    repo = ClipRepository("data/live/metadata.db", wake_word="pepper")
    builder = DatasetBuilder("config.yaml", repo=repo)
    builder.aug_per_sample = 1  # keep the test quick
    builder.noise_only_count = 0

    summary = builder.build()
    assert summary["splits"]["train"]["total"] > 0

    x_train = np.load("data/processed/X_train.npy", mmap_mode="r")
    y_train = np.load("data/processed/y_train.npy")
    assert x_train.shape[1:] == (builder.n_frames, builder.n_mels, 1)
    assert len(x_train) == len(y_train)
    assert set(np.unique(y_train)) <= {0, 1}
    repo.close()
