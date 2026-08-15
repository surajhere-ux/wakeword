"""The single gateway to clip storage.

Everything that reads or writes clips -- the detector's auto-capture, the
guided recorder, the review UI, the dataset builder, pack import/export --
goes through :class:`ClipRepository`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from data_store.schema import (
    LABELS,
    LABEL_TO_TARGET,
    connect,
    ensure_schema,
)
from utils.logger import get_logger

logger = get_logger("data_store.repo")

DEFAULT_DB = "data/live/metadata.db"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def hash_audio(audio: np.ndarray) -> str:
    """Content hash of decoded audio, stable across WAV header differences."""
    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    return hashlib.sha256(pcm.tobytes()).hexdigest()


def _default_session_name(kind: str) -> str:
    labels = {
        "guided": "Prompted session",
        "continuous": "Open mic session",
        "live_capture": "While listening",
        "imported": "Imported session",
    }
    return f"{labels.get(kind, 'Session')} — {time.strftime('%d %b %H:%M')}"


def rms_dbfs(audio: np.ndarray) -> float:
    """RMS level in dBFS. Returns -120.0 for digital silence."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio))))
    if rms <= 1e-10:
        return -120.0
    return float(20.0 * np.log10(rms))


class ClipRepository:
    """Thread-safe repository over the clips table.

    A single connection is shared behind a lock. SQLite in WAL mode handles
    the detector writing while the UI reads.
    """

    def __init__(self, db_path: str | Path = DEFAULT_DB, wake_word: str = "pepper"):
        self.db_path = Path(db_path)
        self.wake_word = wake_word
        self.project_root = Path.cwd()

        ensure_schema(self.db_path, wake_word=wake_word)
        self._conn = connect(self.db_path)
        self._lock = threading.RLock()

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "ClipRepository":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- paths -------------------------------------------------------------

    def to_relative(self, path: str | Path) -> str:
        """Store paths relative to the project root so packs stay portable."""
        p = Path(path)
        try:
            return str(p.resolve().relative_to(self.project_root)).replace("\\", "/")
        except (ValueError, OSError):
            return str(p).replace("\\", "/")

    def resolve_path(self, audio_path: str) -> Path:
        p = Path(audio_path)
        return p if p.is_absolute() else (self.project_root / p)

    # -- writing -----------------------------------------------------------

    def add_clip(
        self,
        *,
        audio_path: str | Path,
        audio: Optional[np.ndarray] = None,
        clip_id: Optional[str] = None,
        source: str = "live_microphone",
        contributor: str = "me",
        candidate_type: str = "triggered",
        label: str = "unreviewed",
        tags: Optional[Sequence[str]] = None,
        prompt: Optional[str] = None,
        session_id: str = "",
        speaker_id: str = "",
        device_id: str = "default",
        sample_rate: int = 16000,
        raw_peak_score: float = 0.0,
        smoothed_peak_score: float = 0.0,
        threshold: float = 0.0,
        score_trace: Optional[Sequence[float]] = None,
        label_source: Optional[str] = None,
        source_pack: Optional[str] = None,
        notes: str = "",
        recorded_at: Optional[str] = None,
        content_hash: Optional[str] = None,
        duration_s: Optional[float] = None,
        level_dbfs: Optional[float] = None,
    ) -> Optional[str]:
        """Insert a clip. Returns the clip id, or ``None`` if it was a duplicate."""
        clip_id = clip_id or str(uuid.uuid4())

        if audio is not None:
            content_hash = content_hash or hash_audio(audio)
            duration_s = duration_s if duration_s is not None else len(audio) / sample_rate
            level_dbfs = level_dbfs if level_dbfs is not None else rms_dbfs(audio)

        row = (
            clip_id,
            self.to_relative(audio_path),
            content_hash,
            recorded_at or _now(),
            _now() if source == "imported" else None,
            source,
            contributor,
            session_id,
            speaker_id,
            device_id,
            self.wake_word,
            candidate_type,
            prompt,
            float(raw_peak_score),
            float(smoothed_peak_score),
            float(threshold),
            json.dumps(list(score_trace or [])),
            duration_s,
            sample_rate,
            level_dbfs,
            label,
            json.dumps(list(tags or [])),
            label_source,
            _now() if label != "unreviewed" else None,
            source_pack,
            notes,
        )

        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO clips (
                        clip_id, audio_path, content_hash, recorded_at, imported_at,
                        source, contributor, session_id, speaker_id, device_id,
                        wake_word, candidate_type, prompt, raw_peak_score,
                        smoothed_peak_score, threshold, score_trace, duration_s,
                        sample_rate, rms_dbfs, label, tags, label_source,
                        labeled_at, source_pack, notes
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    row,
                )
                self._conn.commit()
            except sqlite3.IntegrityError:
                # Unique index on content_hash -- we already have this audio.
                logger.debug("Duplicate clip rejected (hash %s)", (content_hash or "")[:12])
                return None

        return clip_id

    def set_label(
        self,
        clip_id: str,
        label: str,
        tags: Optional[Sequence[str]] = None,
        *,
        label_source: str = "manual",
        batch_id: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> bool:
        """Set a clip's label, recording the previous value for undo."""
        if label not in LABELS:
            raise ValueError(f"Unknown label {label!r}; expected one of {LABELS}")

        with self._lock:
            prev = self._conn.execute(
                "SELECT label, tags FROM clips WHERE clip_id=?", (clip_id,)
            ).fetchone()
            if prev is None:
                return False

            new_tags = json.dumps(list(tags)) if tags is not None else prev["tags"]

            self._conn.execute(
                """
                UPDATE clips
                   SET label=?, tags=?, label_source=?, labeled_at=?,
                       notes=COALESCE(?, notes)
                 WHERE clip_id=?
                """,
                (label, new_tags, label_source, _now(), notes, clip_id),
            )
            self._conn.execute(
                """
                INSERT INTO label_history
                    (clip_id, old_label, new_label, old_tags, new_tags, changed_at, batch_id)
                VALUES (?,?,?,?,?,?,?)
                """,
                (clip_id, prev["label"], label, prev["tags"], new_tags, _now(), batch_id),
            )
            self._conn.commit()
        return True

    def bulk_set_label(
        self,
        clip_ids: Iterable[str],
        label: str,
        tags: Optional[Sequence[str]] = None,
        *,
        label_source: str = "manual",
    ) -> dict:
        """Label many clips as one undoable batch."""
        batch_id = str(uuid.uuid4())
        updated = 0
        for clip_id in clip_ids:
            if self.set_label(
                clip_id, label, tags, label_source=label_source, batch_id=batch_id
            ):
                updated += 1
        return {"batch_id": batch_id, "updated": updated}

    def undo_last(self) -> dict:
        """Revert the most recent labeling action (single clip or whole batch)."""
        with self._lock:
            last = self._conn.execute(
                "SELECT * FROM label_history ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if last is None:
                return {"reverted": 0}

            if last["batch_id"]:
                entries = self._conn.execute(
                    "SELECT * FROM label_history WHERE batch_id=?", (last["batch_id"],)
                ).fetchall()
            else:
                entries = [last]

            for entry in entries:
                self._conn.execute(
                    "UPDATE clips SET label=?, tags=? WHERE clip_id=?",
                    (entry["old_label"], entry["old_tags"], entry["clip_id"]),
                )
                self._conn.execute("DELETE FROM label_history WHERE id=?", (entry["id"],))

            self._conn.commit()
            return {"reverted": len(entries), "label": last["old_label"]}

    def set_window(
        self,
        clip_id: str,
        offset_s: float,
        score: Optional[float] = None,
        source: str = "model",
    ) -> bool:
        """Record which 1.5 s of a clip the model should be trained on.

        Cached rather than recomputed per build: locating a wake word costs a
        forward pass per candidate offset, and where a word sits in a recording
        does not change.
        """
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE clips
                   SET window_offset_s=?, window_score=?, window_source=?
                 WHERE clip_id=?
                """,
                (float(offset_s), score, source, clip_id),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    def clear_windows(self, labels: Optional[Sequence[str]] = None) -> int:
        """Forget located windows so they are recomputed by a better model."""
        clause, params = "", []
        if labels:
            clause = f" WHERE label IN ({','.join('?' * len(labels))})"
            params = list(labels)
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE clips SET window_offset_s=NULL, window_score=NULL, "
                f"window_source=NULL{clause}",
                params,
            )
            self._conn.commit()
        return cursor.rowcount

    def delete_clip(self, clip_id: str, remove_file: bool = True) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT audio_path FROM clips WHERE clip_id=?", (clip_id,)
            ).fetchone()
            if row is None:
                return False
            self._conn.execute("DELETE FROM clips WHERE clip_id=?", (clip_id,))
            self._conn.execute("DELETE FROM label_history WHERE clip_id=?", (clip_id,))
            self._conn.commit()

        if remove_file:
            try:
                self.resolve_path(row["audio_path"]).unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Could not delete %s: %s", row["audio_path"], exc)
        return True

    # -- reading -----------------------------------------------------------

    def get_clip(self, clip_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM clips WHERE clip_id=?", (clip_id,)
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def query(
        self,
        *,
        labels: Optional[Sequence[str]] = None,
        contributors: Optional[Sequence[str]] = None,
        sources: Optional[Sequence[str]] = None,
        candidate_types: Optional[Sequence[str]] = None,
        sessions: Optional[Sequence[str]] = None,
        window_sources: Optional[Sequence[str]] = None,
        tags: Optional[Sequence[str]] = None,
        wake_word: Optional[str] = None,
        source_pack: Optional[str] = None,
        min_score: Optional[float] = None,
        max_score: Optional[float] = None,
        search: Optional[str] = None,
        order_by: str = "recorded_at",
        descending: bool = True,
        limit: int = 100,
        offset: int = 0,
    ) -> dict:
        """Filtered, paginated clip listing. Returns ``{items, total, offset, limit}``."""
        where: list[str] = []
        params: list[Any] = []

        def _in(column: str, values: Optional[Sequence[str]]) -> None:
            if values:
                where.append(f"{column} IN ({','.join('?' * len(values))})")
                params.extend(values)

        _in("label", labels)
        _in("contributor", contributors)
        _in("source", sources)
        _in("candidate_type", candidate_types)
        _in("session_id", sessions)
        _in("window_source", window_sources)

        if wake_word:
            where.append("wake_word = ?")
            params.append(wake_word)
        if source_pack:
            where.append("source_pack = ?")
            params.append(source_pack)
        if min_score is not None:
            where.append("COALESCE(smoothed_peak_score, 0) >= ?")
            params.append(min_score)
        if max_score is not None:
            where.append("COALESCE(smoothed_peak_score, 0) <= ?")
            params.append(max_score)
        if search:
            where.append("(COALESCE(notes,'') LIKE ? OR COALESCE(prompt,'') LIKE ?)")
            params.extend([f"%{search}%", f"%{search}%"])
        if tags:
            # tags is a JSON array; a LIKE on the quoted tag is exact enough here.
            for tag in tags:
                where.append("tags LIKE ?")
                params.append(f'%"{tag}"%')

        clause = f" WHERE {' AND '.join(where)}" if where else ""

        allowed_order = {
            "recorded_at",
            "smoothed_peak_score",
            "duration_s",
            "label",
            "contributor",
            "rms_dbfs",
        }
        if order_by not in allowed_order:
            order_by = "recorded_at"
        direction = "DESC" if descending else "ASC"

        with self._lock:
            total = self._conn.execute(
                f"SELECT COUNT(*) AS n FROM clips{clause}", params
            ).fetchone()["n"]
            rows = self._conn.execute(
                f"SELECT * FROM clips{clause} ORDER BY {order_by} {direction} "
                f"LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()

        return {
            "items": [self._row_to_dict(r) for r in rows],
            "total": total,
            "offset": offset,
            "limit": limit,
        }

    def stats(self) -> dict:
        """Counts by label, contributor, source, and training target."""
        with self._lock:
            by_label = {
                r["label"]: r["n"]
                for r in self._conn.execute(
                    "SELECT label, COUNT(*) AS n FROM clips GROUP BY label"
                )
            }
            by_contributor = {
                (r["contributor"] or "unknown"): r["n"]
                for r in self._conn.execute(
                    "SELECT contributor, COUNT(*) AS n FROM clips GROUP BY contributor"
                )
            }
            by_source = {
                (r["source"] or "unknown"): r["n"]
                for r in self._conn.execute(
                    "SELECT source, COUNT(*) AS n FROM clips GROUP BY source"
                )
            }
            total = self._conn.execute("SELECT COUNT(*) AS n FROM clips").fetchone()["n"]
            # Positives where the model could not find the wake word, so the
            # loudest part was used instead. A guess that turns out wrong
            # trains "background is the wake word", so it is worth surfacing.
            needs_window_check = self._conn.execute(
                "SELECT COUNT(*) AS n FROM clips "
                "WHERE label='wake_word' AND window_source='energy'"
            ).fetchone()["n"]
            duration = self._conn.execute(
                "SELECT COALESCE(SUM(duration_s), 0) AS s FROM clips"
            ).fetchone()["s"]

        positives = by_label.get("wake_word", 0)
        negatives = by_label.get("hard_negative", 0) + by_label.get("background", 0)

        for label in LABELS:
            by_label.setdefault(label, 0)

        return {
            "total": total,
            "by_label": by_label,
            "by_contributor": by_contributor,
            "by_source": by_source,
            "positives": positives,
            "negatives": negatives,
            "neg_pos_ratio": round(negatives / positives, 2) if positives else None,
            "unreviewed": by_label.get("unreviewed", 0),
            "needs_window_check": needs_window_check,
            "total_duration_s": round(duration or 0.0, 1),
        }

    def training_clips(self, wake_word: Optional[str] = None) -> list[dict]:
        """Every labeled clip that should enter the dataset, with its target."""
        labels = [lbl for lbl, target in LABEL_TO_TARGET.items() if target is not None]
        result = self.query(
            labels=labels, wake_word=wake_word, limit=1_000_000, offset=0
        )
        for item in result["items"]:
            item["target"] = LABEL_TO_TARGET[item["label"]]
        return result["items"]

    def noise_clips(self) -> list[dict]:
        """Background clips, used as real-world noise for augmentation."""
        return self.query(labels=["background"], limit=1_000_000)["items"]

    def contributors(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT COALESCE(contributor, 'unknown') AS name,
                       COUNT(*) AS clips,
                       SUM(CASE WHEN label='wake_word' THEN 1 ELSE 0 END) AS wake_word,
                       SUM(CASE WHEN label='unreviewed' THEN 1 ELSE 0 END) AS unreviewed,
                       MIN(recorded_at) AS first_seen,
                       MAX(recorded_at) AS last_seen
                  FROM clips GROUP BY contributor ORDER BY clips DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def hashes(self) -> set[str]:
        """Every known content hash -- used to dedupe imports."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT content_hash FROM clips WHERE content_hash IS NOT NULL"
            ).fetchall()
        return {r["content_hash"] for r in rows}

    # -- maintenance -------------------------------------------------------

    def backfill_metadata(self, progress=None) -> dict:
        """Compute content hashes, durations, and levels for clips missing them.

        Migrated v1 rows have no hash, so imports cannot dedupe against them
        until this has run once.
        """
        import soundfile as sf

        with self._lock:
            rows = self._conn.execute(
                "SELECT clip_id, audio_path FROM clips WHERE content_hash IS NULL"
            ).fetchall()

        total = len(rows)
        done = missing = duplicate = 0

        for i, row in enumerate(rows):
            path = self.resolve_path(row["audio_path"])
            if not path.exists():
                missing += 1
                continue
            try:
                audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                with self._lock:
                    self._conn.execute(
                        """
                        UPDATE clips
                           SET content_hash=?, duration_s=?, sample_rate=?, rms_dbfs=?
                         WHERE clip_id=?
                        """,
                        (
                            hash_audio(audio),
                            len(audio) / sr,
                            sr,
                            rms_dbfs(audio),
                            row["clip_id"],
                        ),
                    )
                done += 1
            except sqlite3.IntegrityError:
                # Byte-identical audio already exists. Keep the row for
                # provenance but take it out of the training pool.
                with self._lock:
                    self._conn.execute(
                        """
                        UPDATE clips
                           SET label='ignore', label_source='dedupe',
                               notes='Exact duplicate of an existing clip'
                         WHERE clip_id=?
                        """,
                        (row["clip_id"],),
                    )
                duplicate += 1
            except Exception as exc:
                logger.warning("Backfill failed for %s: %s", path.name, exc)
                missing += 1

            if progress and (i % 25 == 0 or i == total - 1):
                progress(i + 1, total)

        with self._lock:
            self._conn.commit()

        result = {
            "scanned": total,
            "updated": done,
            "missing_files": missing,
            "duplicates": duplicate,
        }
        logger.info("Backfill complete: %s", result)
        return result

    def prune_missing(self) -> int:
        """Drop rows whose audio file no longer exists."""
        with self._lock:
            rows = self._conn.execute("SELECT clip_id, audio_path FROM clips").fetchall()

        gone = [r["clip_id"] for r in rows if not self.resolve_path(r["audio_path"]).exists()]
        if gone:
            with self._lock:
                self._conn.executemany(
                    "DELETE FROM clips WHERE clip_id=?", [(c,) for c in gone]
                )
                self._conn.commit()
        return len(gone)

    # -- sessions ----------------------------------------------------------

    def start_session(
        self,
        *,
        session_id: Optional[str] = None,
        name: str = "",
        kind: str = "guided",
        contributor: str = "me",
        template_id: Optional[str] = None,
        notes: str = "",
    ) -> dict:
        """Open a recording session. Re-opening an existing id just returns it."""
        session_id = session_id or f"{kind}_{int(time.time())}_{uuid.uuid4().hex[:6]}"

        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if existing is not None:
                # Reopening: clear the end marker so more clips can be added.
                self._conn.execute(
                    "UPDATE sessions SET ended_at=NULL WHERE session_id=?", (session_id,)
                )
                self._conn.commit()
                return self.get_session(session_id)

            self._conn.execute(
                """
                INSERT INTO sessions
                    (session_id, name, kind, contributor, wake_word,
                     template_id, started_at, ended_at, notes)
                VALUES (?,?,?,?,?,?,?,NULL,?)
                """,
                (
                    session_id,
                    name or _default_session_name(kind),
                    kind,
                    contributor,
                    self.wake_word,
                    template_id,
                    _now(),
                    notes,
                ),
            )
            self._conn.commit()

        return self.get_session(session_id)

    def end_session(self, session_id: str) -> Optional[dict]:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET ended_at=? WHERE session_id=? AND ended_at IS NULL",
                (_now(), session_id),
            )
            self._conn.commit()
        return self.get_session(session_id)

    def update_session(self, session_id: str, *, name: Optional[str] = None,
                       notes: Optional[str] = None) -> Optional[dict]:
        with self._lock:
            self._conn.execute(
                """
                UPDATE sessions
                   SET name = COALESCE(?, name), notes = COALESCE(?, notes)
                 WHERE session_id = ?
                """,
                (name, notes, session_id),
            )
            self._conn.commit()
        return self.get_session(session_id)

    def get_session(self, session_id: str) -> Optional[dict]:
        rows = self.list_sessions(session_id=session_id)
        return rows[0] if rows else None

    def list_sessions(self, *, session_id: Optional[str] = None,
                      kinds: Optional[Sequence[str]] = None,
                      limit: int = 200) -> list[dict]:
        """Sessions with their clip counts and review progress."""
        where, params = [], []
        if session_id:
            where.append("s.session_id = ?")
            params.append(session_id)
        if kinds:
            where.append(f"s.kind IN ({','.join('?' * len(kinds))})")
            params.extend(kinds)
        clause = f" WHERE {' AND '.join(where)}" if where else ""

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT s.*,
                       COUNT(c.clip_id)                                        AS clip_count,
                       COALESCE(SUM(c.duration_s), 0)                          AS duration_s,
                       SUM(CASE WHEN c.label='unreviewed' THEN 1 ELSE 0 END)   AS n_unreviewed,
                       SUM(CASE WHEN c.label='wake_word' THEN 1 ELSE 0 END)    AS n_wake_word,
                       SUM(CASE WHEN c.label='hard_negative' THEN 1 ELSE 0 END) AS n_hard_negative,
                       SUM(CASE WHEN c.label='background' THEN 1 ELSE 0 END)   AS n_background,
                       SUM(CASE WHEN c.label='ignore' THEN 1 ELSE 0 END)       AS n_ignore
                  FROM sessions s
                  LEFT JOIN clips c ON c.session_id = s.session_id
                  {clause}
              GROUP BY s.session_id
              ORDER BY s.started_at DESC
                 LIMIT ?
                """,
                (*params, limit),
            ).fetchall()

        result = []
        for row in rows:
            item = dict(row)
            item["duration_s"] = round(item["duration_s"] or 0.0, 1)
            item["open"] = item["ended_at"] is None
            # Counts are prefixed in SQL because `wake_word` is also a column on
            # sessions; an unprefixed alias silently shadowed the phrase.
            item["by_label"] = {
                label: int(item.pop(f"n_{label}") or 0)
                for label in ("unreviewed", "wake_word", "hard_negative", "background", "ignore")
            }
            item["unreviewed"] = item["by_label"]["unreviewed"]
            result.append(item)
        return result

    def delete_session(self, session_id: str, *, delete_clips: bool = False) -> dict:
        """Remove a session. Clips are kept by default and simply unlinked."""
        clips = self.query(sessions=[session_id], limit=1_000_000)["items"]

        removed = 0
        if delete_clips:
            for clip in clips:
                if self.delete_clip(clip["clip_id"]):
                    removed += 1
        else:
            with self._lock:
                self._conn.execute(
                    "UPDATE clips SET session_id='' WHERE session_id=?", (session_id,)
                )

        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
            self._conn.commit()

        return {"deleted": True, "clips_deleted": removed, "clips_kept": len(clips) - removed}

    # -- packs -------------------------------------------------------------

    def record_pack(self, pack: dict) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO packs (
                    pack_id, name, contributor, wake_word, created_at,
                    imported_at, clip_count, added_count, duplicate_count, manifest
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    pack["pack_id"],
                    pack.get("name"),
                    pack.get("contributor"),
                    pack.get("wake_word"),
                    pack.get("created_at"),
                    _now(),
                    pack.get("clip_count", 0),
                    pack.get("added_count", 0),
                    pack.get("duplicate_count", 0),
                    json.dumps(pack.get("manifest", {})),
                ),
            )
            self._conn.commit()

    def list_packs(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM packs ORDER BY imported_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        item = dict(row)
        for key in ("tags", "score_trace"):
            raw = item.get(key)
            try:
                item[key] = json.loads(raw) if raw else []
            except (TypeError, ValueError):
                item[key] = []
        return item
