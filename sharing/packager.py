"""Export and import of ``.pepperpack`` files.

The format is deliberately boring -- a plain ZIP with a JSON manifest, a CSV of
labels, and a folder of 16 kHz mono WAVs. It survives being emailed, put on a
USB stick, or sent through a chat app, and it can be opened by hand if anything
ever goes wrong.

Import is content-addressed: every clip carries a SHA-256 of its decoded PCM,
so re-importing the same pack twice, or importing two packs that overlap, never
duplicates data.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import time
import uuid
import zipfile
from pathlib import Path
from typing import Iterable, Optional, Sequence

import soundfile as sf

from data_store import ClipRepository
from data_store.repository import hash_audio
from utils.logger import get_logger

logger = get_logger("sharing.pack")

#: v2 adds session grouping. v1 packs still import -- their clips simply have
#: no session, exactly as before.
SCHEMA_VERSION = 2
PACK_SUFFIX = ".pepperpack"
MANIFEST_NAME = "manifest.json"
LABELS_NAME = "labels.csv"
CLIPS_DIR = "clips"

CSV_FIELDS = (
    "clip_id", "label", "tags", "prompt", "candidate_type", "source",
    "contributor", "speaker_id", "session_id", "recorded_at", "duration_s",
    "sample_rate", "rms_dbfs", "content_hash", "notes",
)


class PackError(Exception):
    """Raised when a pack is malformed or incompatible."""


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_pack(
    repo: ClipRepository,
    output_path: str | Path,
    *,
    contributor: str = "me",
    wake_word: str = "pepper",
    clips: Optional[Sequence[dict]] = None,
    labels: Optional[Sequence[str]] = None,
    contributors: Optional[Sequence[str]] = None,
    include_unreviewed: bool = False,
    note: str = "",
    ctx=None,
) -> dict:
    """Write a pack containing the selected clips."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if clips is None:
        wanted = list(labels) if labels else ["wake_word", "hard_negative", "background"]
        if include_unreviewed and "unreviewed" not in wanted:
            wanted.append("unreviewed")
        clips = repo.query(labels=wanted, contributors=contributors, limit=1_000_000)["items"]

    if not clips:
        raise PackError("No clips matched the selection")

    pack_id = str(uuid.uuid4())
    written = 0
    missing = 0
    entries = []

    if ctx:
        ctx.log(f"Packing {len(clips)} clips")

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        rows = io.StringIO()
        writer = csv.DictWriter(rows, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()

        for i, clip in enumerate(clips):
            if ctx:
                ctx.check_cancelled()

            source = repo.resolve_path(clip["audio_path"])
            if not source.exists():
                missing += 1
                continue

            archive.write(source, f"{CLIPS_DIR}/{clip['clip_id']}.wav")

            row = {key: clip.get(key) for key in CSV_FIELDS}
            row["tags"] = "|".join(clip.get("tags") or [])
            row["contributor"] = clip.get("contributor") or contributor
            writer.writerow(row)

            entries.append({"clip_id": clip["clip_id"], "sha256": clip.get("content_hash")})
            written += 1

            if ctx and i % 25 == 0:
                ctx.progress(0.1 + 0.85 * (i + 1) / len(clips), "packing",
                             f"{written} clips packed")

        archive.writestr(LABELS_NAME, rows.getvalue())

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "pack_id": pack_id,
            "name": output_path.stem,
            "wake_word": wake_word,
            "contributor": contributor,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "clip_count": written,
            "missing_files": missing,
            "note": note,
            "label_counts": _count(clips, "label"),
            "sessions": _sessions_for(repo, clips),
            "clips": entries,
        }
        archive.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2))

    size_mb = output_path.stat().st_size / 1024 / 1024
    if ctx:
        ctx.log(f"Wrote {output_path.name} — {written} clips, {size_mb:.1f} MB")
        ctx.progress(1.0, "done", "Pack ready")

    return {
        "path": str(output_path),
        "pack_id": pack_id,
        "clip_count": written,
        "missing_files": missing,
        "size_mb": round(size_mb, 2),
        "label_counts": manifest["label_counts"],
    }


def _sessions_for(repo: ClipRepository, clips: Iterable[dict]) -> list[dict]:
    """Session rows for whatever the packed clips belong to.

    Without this a contributor's recordings arrive as one undifferentiated
    heap; with it, "Alex's music session" is still one thing you can label or
    discard in a single action.
    """
    wanted = {c.get("session_id") for c in clips if c.get("session_id")}
    if not wanted:
        return []

    return [
        {
            "session_id": row["session_id"],
            "name": row.get("name"),
            "kind": row.get("kind"),
            "started_at": row.get("started_at"),
            "ended_at": row.get("ended_at"),
            "notes": row.get("notes"),
        }
        for row in repo.list_sessions(limit=1000)
        if row["session_id"] in wanted
    ]


def _count(clips: Iterable[dict], key: str) -> dict:
    counts: dict[str, int] = {}
    for clip in clips:
        value = clip.get(key) or "unknown"
        counts[value] = counts.get(value, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Inspect / import
# ---------------------------------------------------------------------------


def inspect_pack(pack_path: str | Path) -> dict:
    """Read a pack's manifest without importing anything."""
    pack_path = Path(pack_path)
    if not pack_path.exists():
        raise PackError(f"{pack_path} does not exist")

    try:
        with zipfile.ZipFile(pack_path) as archive:
            if MANIFEST_NAME not in archive.namelist():
                raise PackError("Not a pepperpack: manifest.json is missing")
            manifest = json.loads(archive.read(MANIFEST_NAME))
            manifest["file_count"] = sum(
                1 for n in archive.namelist() if n.startswith(f"{CLIPS_DIR}/")
            )
    except zipfile.BadZipFile as exc:
        raise PackError(f"Not a valid ZIP archive: {exc}") from exc

    manifest["size_mb"] = round(pack_path.stat().st_size / 1024 / 1024, 2)
    return manifest


def import_pack(
    repo: ClipRepository,
    pack_path: str | Path,
    *,
    dest_dir: str | Path = "data/imported",
    contributor_override: Optional[str] = None,
    allow_wake_word_mismatch: bool = False,
    review_all: bool = True,
    ctx=None,
) -> dict:
    """Import a pack, skipping anything already present.

    ``review_all`` marks incoming clips ``unreviewed`` so somebody else's
    labels are proposals rather than facts. The original label is kept in the
    notes so review is a confirmation, not a re-listen from scratch.
    """
    pack_path = Path(pack_path)
    manifest = inspect_pack(pack_path)

    if manifest.get("schema_version", 0) > SCHEMA_VERSION:
        raise PackError(
            f"Pack was made by a newer version (schema {manifest['schema_version']}); "
            f"this build understands up to {SCHEMA_VERSION}"
        )

    pack_wake_word = (manifest.get("wake_word") or "").lower()
    if pack_wake_word and pack_wake_word != repo.wake_word.lower():
        if not allow_wake_word_mismatch:
            raise PackError(
                f"This pack is for the wake word '{manifest['wake_word']}' but your "
                f"project uses '{repo.wake_word}'. Import anyway to keep the clips "
                f"as negatives."
            )

    contributor = contributor_override or manifest.get("contributor") or "friend"
    pack_name = manifest.get("name") or pack_path.stem

    dest = Path(dest_dir) / f"{contributor}_{manifest.get('pack_id', 'pack')[:8]}"
    dest.mkdir(parents=True, exist_ok=True)

    known_hashes = repo.hashes()
    added = duplicates = failed = 0

    if ctx:
        ctx.log(f"Importing {manifest.get('clip_count', '?')} clips from {contributor}")

    # Session ids are only unique within the machine that made them, so they
    # are namespaced by pack on the way in. Two friends who both recorded a
    # "music" session keep two separate sessions here.
    session_map = _import_sessions(repo, manifest, contributor)

    with zipfile.ZipFile(pack_path) as archive:
        rows = _read_labels(archive)
        total = max(len(rows), 1)

        for i, row in enumerate(rows):
            if ctx:
                ctx.check_cancelled()

            clip_id = row.get("clip_id")
            member = f"{CLIPS_DIR}/{clip_id}.wav"
            if not clip_id or member not in archive.namelist():
                failed += 1
                continue

            try:
                raw = archive.read(member)
                audio, sample_rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
            except Exception as exc:
                logger.warning("Skipping %s: %s", clip_id, exc)
                failed += 1
                continue

            digest = hash_audio(audio)
            if digest in known_hashes:
                duplicates += 1
                continue

            target = dest / f"{clip_id}.wav"
            target.write_bytes(raw)

            original_label = (row.get("label") or "unreviewed").strip()
            label = "unreviewed" if review_all else original_label
            if pack_wake_word and pack_wake_word != repo.wake_word.lower():
                # A different wake word is, by definition, not ours.
                label = "hard_negative"

            note = row.get("notes") or ""
            if review_all and original_label != "unreviewed":
                note = f"{contributor} labelled this '{original_label}'. {note}".strip()

            stored = repo.add_clip(
                audio_path=target,
                audio=audio,
                clip_id=clip_id,
                source="imported",
                contributor=contributor,
                candidate_type=row.get("candidate_type") or "imported",
                label=label,
                tags=[t for t in (row.get("tags") or "").split("|") if t],
                prompt=row.get("prompt"),
                speaker_id=row.get("speaker_id") or contributor,
                session_id=session_map.get(row.get("session_id") or "", ""),
                sample_rate=int(sample_rate),
                recorded_at=row.get("recorded_at"),
                content_hash=digest,
                label_source="imported",
                source_pack=pack_name,
                notes=note,
            )

            if stored is None:
                target.unlink(missing_ok=True)
                duplicates += 1
            else:
                known_hashes.add(digest)
                added += 1

            if ctx and i % 20 == 0:
                ctx.progress(0.05 + 0.9 * (i + 1) / total, "importing",
                             f"{added} added, {duplicates} already had")

    repo.record_pack({
        "pack_id": manifest.get("pack_id", str(uuid.uuid4())),
        "name": pack_name,
        "contributor": contributor,
        "wake_word": manifest.get("wake_word"),
        "created_at": manifest.get("created_at"),
        "clip_count": manifest.get("clip_count", 0),
        "added_count": added,
        "duplicate_count": duplicates,
        "manifest": {k: v for k, v in manifest.items() if k != "clips"},
    })

    result = {
        "contributor": contributor,
        "pack_name": pack_name,
        "added": added,
        "duplicates": duplicates,
        "failed": failed,
        "wake_word": manifest.get("wake_word"),
        "needs_review": added if review_all else 0,
    }
    if ctx:
        ctx.log(
            f"Imported {added} new clips from {contributor} "
            f"({duplicates} already had, {failed} unreadable)"
        )
    logger.info("Pack import: %s", result)
    return result


def _import_sessions(repo: ClipRepository, manifest: dict, contributor: str) -> dict:
    """Recreate the pack's sessions locally. Returns old id -> new id."""
    pack_id = (manifest.get("pack_id") or "pack")[:8]
    mapping: dict[str, str] = {}

    for session in manifest.get("sessions") or []:
        old = session.get("session_id")
        if not old:
            continue
        new = f"{contributor}-{pack_id}-{old}"[:120]
        repo.start_session(
            session_id=new,
            name=f"{session.get('name') or 'Session'} · {contributor}",
            kind="imported",
            contributor=contributor,
            notes=session.get("notes") or "",
        )
        repo.end_session(new)
        mapping[old] = new

    return mapping


def _read_labels(archive: zipfile.ZipFile) -> list[dict]:
    if LABELS_NAME not in archive.namelist():
        raise PackError("Not a pepperpack: labels.csv is missing")
    text = archive.read(LABELS_NAME).decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def cleanup_pack_files(dest_dir: str | Path = "data/imported") -> int:
    """Remove imported audio folders that no longer have clips in the database."""
    dest = Path(dest_dir)
    if not dest.exists():
        return 0
    removed = 0
    for folder in dest.iterdir():
        if folder.is_dir() and not any(folder.iterdir()):
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
    return removed
