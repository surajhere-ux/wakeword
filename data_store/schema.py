"""SQLite schema, migrations, and the shared label vocabulary.

The v1 database used *detector-outcome* labels (``correct`` / ``false_positive``
/ ``missed`` / ``ignore``) whose meaning depended on ``candidate_type``. That
ambiguity is why "correct" could mean either "yes that is the wake word" or
"the detector was right to stay quiet".

v2 replaces them with *content* labels that mean exactly one thing each, and
migrates every existing row deterministically.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Optional

from utils.logger import get_logger

logger = get_logger("data_store.schema")

SCHEMA_VERSION = 4

# ---------------------------------------------------------------------------
# Label vocabulary
# ---------------------------------------------------------------------------

#: What the clip actually contains. This is the only thing a reviewer judges.
LABELS = (
    "wake_word",      # Someone says the wake word. Trains as positive.
    "hard_negative",  # Speech or sound that is NOT the wake word. Negative.
    "background",     # Ambience, music, TV, room tone. Negative + noise source.
    "ignore",         # Unusable (clipped, empty, wrong wake word). Excluded.
    "unreviewed",     # Not yet judged. Excluded.
)

#: What each label means, shown in the review UI so nobody has to guess.
LABEL_HELP = {
    "wake_word": "Someone says the wake word. Trains as a positive.",
    "hard_negative": "Speech or a sound that is NOT the wake word.",
    "background": "Music, TV, or room tone. Also used as noise for augmentation.",
    "ignore": "Unusable — clipped, empty, or the wrong wake word.",
    "unreviewed": "Not judged yet.",
}

#: Training target for each label. ``None`` means "exclude from the dataset".
LABEL_TO_TARGET = {
    "wake_word": 1,
    "hard_negative": 0,
    "background": 0,
    "ignore": None,
    "unreviewed": None,
}

#: Free-form descriptors. Drive the noise corpus and the evaluation sets.
TAGS = (
    "music",
    "tv",
    "other_speech",
    "silence",
    "far_field",
    "whisper",
    "noisy",
    "phone",
)

#: How the clip came to exist.
CANDIDATE_TYPES = (
    "triggered",          # Detector fired
    "near_miss",          # Scored high but did not fire
    "background_sample",  # Random ambient sample
    "prompted",           # Guided recording session
    "continuous",         # Segment of an open-mic session, reviewed afterwards
    "imported",           # Came from a contributor pack
)

#: What a recording session was for. Sessions group clips so a whole sitting
#: can be reviewed, renamed, exported or thrown away as one thing.
SESSION_KINDS = (
    "guided",         # Worked through prompts
    "continuous",     # Open mic, everything kept for review afterwards
    "live_capture",   # Auto-captured by the detector while listening
    "imported",       # Arrived inside a contributor pack
)

#: v1 (label, candidate_type) -> v2 label. Confirmed with the project owner:
#: "correct" meant "the detector behaved correctly", not "this is the wake word".
_V1_LABEL_MAP = {
    ("correct", "triggered"): "wake_word",          # fired, and rightly so
    ("correct", "near_miss"): "hard_negative",      # rightly stayed quiet
    ("correct", "background_sample"): "background",  # rightly stayed quiet
    ("false_positive", None): "hard_negative",      # fired, but should not have
    ("missed", None): "wake_word",                  # should have fired
    ("ignore", None): "ignore",
    ("unreviewed", None): "unreviewed",
    ("hard_negative", None): "hard_negative",       # written by tools/stt_labeler
}


def map_v1_label(label: Optional[str], candidate_type: Optional[str]) -> str:
    """Translate a v1 (label, candidate_type) pair to a v2 content label."""
    label = (label or "unreviewed").strip()
    candidate_type = (candidate_type or "").strip()

    exact = _V1_LABEL_MAP.get((label, candidate_type))
    if exact is not None:
        return exact

    wildcard = _V1_LABEL_MAP.get((label, None))
    if wildcard is not None:
        return wildcard

    logger.warning("Unknown v1 label %r/%r -> unreviewed", label, candidate_type)
    return "unreviewed"


# ---------------------------------------------------------------------------
# Table definitions
# ---------------------------------------------------------------------------

_CLIPS_DDL = """
CREATE TABLE IF NOT EXISTS clips (
    clip_id             TEXT PRIMARY KEY,
    audio_path          TEXT NOT NULL,      -- relative to the project root
    content_hash        TEXT,               -- sha256 of the decoded PCM
    recorded_at         TEXT,
    imported_at         TEXT,

    source              TEXT,               -- live_microphone|guided_recording|imported
    contributor         TEXT,               -- who recorded it
    session_id          TEXT,
    speaker_id          TEXT,
    device_id           TEXT,
    wake_word           TEXT,               -- phrase this clip pertains to

    candidate_type      TEXT,
    prompt              TEXT,               -- guided-recording prompt shown
    raw_peak_score      REAL,
    smoothed_peak_score REAL,
    threshold           REAL,
    score_trace         TEXT,               -- JSON array

    duration_s          REAL,
    sample_rate         INTEGER,
    rms_dbfs            REAL,

    -- Which 1.5 s of the recording the model is trained on. Real clips are
    -- all longer than the window, and cropping to the start silently turns a
    -- positive whose word arrives late into a positive with no wake word in it.
    window_offset_s     REAL,
    window_score        REAL,               -- model confidence at that offset
    window_source       TEXT,               -- model|energy|short|manual

    label               TEXT NOT NULL DEFAULT 'unreviewed',
    tags                TEXT NOT NULL DEFAULT '[]',   -- JSON array
    label_source        TEXT,               -- manual|migrated|prompt|stt|imported
    labeled_at          TEXT,

    source_pack         TEXT,               -- pack name if imported
    notes               TEXT,

    legacy_label        TEXT,               -- preserved v1 values
    legacy_candidate_type TEXT,

    stt_primary         TEXT,
    stt_secondary       TEXT
)
"""

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_clips_label ON clips(label)",
    "CREATE INDEX IF NOT EXISTS idx_clips_contributor ON clips(contributor)",
    "CREATE INDEX IF NOT EXISTS idx_clips_source ON clips(source)",
    "CREATE INDEX IF NOT EXISTS idx_clips_recorded ON clips(recorded_at)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_clips_hash ON clips(content_hash)"
    " WHERE content_hash IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_clips_session ON clips(session_id)",
    "CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at)",
)

_META_DDL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
)
"""

_HISTORY_DDL = """
CREATE TABLE IF NOT EXISTS label_history (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id    TEXT NOT NULL,
    old_label  TEXT,
    new_label  TEXT,
    old_tags   TEXT,
    new_tags   TEXT,
    changed_at TEXT NOT NULL,
    batch_id   TEXT
)
"""

_SESSIONS_DDL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id  TEXT PRIMARY KEY,
    name        TEXT,
    kind        TEXT NOT NULL DEFAULT 'guided',
    contributor TEXT,
    wake_word   TEXT,
    template_id TEXT,
    started_at  TEXT,
    ended_at    TEXT,
    notes       TEXT
)
"""

_PACKS_DDL = """
CREATE TABLE IF NOT EXISTS packs (
    pack_id     TEXT PRIMARY KEY,
    name        TEXT,
    contributor TEXT,
    wake_word   TEXT,
    created_at  TEXT,
    imported_at TEXT,
    clip_count  INTEGER,
    added_count INTEGER,
    duplicate_count INTEGER,
    manifest    TEXT
)
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a connection with sane always-on-detector defaults."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # WAL lets the detector write clips while the UI reads them.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _get_version(conn: sqlite3.Connection) -> int:
    tables = {
        r["name"]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if "schema_meta" not in tables:
        return 1 if "clips" in tables else 0
    row = conn.execute(
        "SELECT value FROM schema_meta WHERE key='schema_version'"
    ).fetchone()
    return int(row["value"]) if row else 1


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}


def ensure_schema(db_path: str | Path, wake_word: str = "pepper") -> dict:
    """Create or migrate the database. Idempotent and safe to call on every start.

    Returns a summary dict describing what happened.
    """
    conn = connect(db_path)
    summary: dict = {"created": False, "migrated_rows": 0, "from_version": None}

    try:
        version = _get_version(conn)
        summary["from_version"] = version

        conn.execute(_META_DDL)
        conn.execute(_HISTORY_DDL)
        conn.execute(_PACKS_DDL)
        conn.execute(_SESSIONS_DDL)

        if version == 0:
            conn.execute(_CLIPS_DDL)
            summary["created"] = True

        elif version == 1:
            summary["migrated_rows"] = _migrate_v1_to_v2(conn, wake_word)

        else:
            # Already v2 or later -- make sure the table exists (fresh file edge case).
            conn.execute(_CLIPS_DDL)

        if version and version < 4:
            # v4 adds the training-window columns. Nothing to backfill: an
            # absent offset means "not located yet", and the dataset build
            # fills them in on demand.
            _add_columns(conn, "clips", {
                "window_offset_s": "REAL",
                "window_score": "REAL",
                "window_source": "TEXT",
            })

        if version and version < 3:
            # v3 only adds the sessions table (created above). Clips recorded
            # before it existed still carry a session_id, so adopt those rather
            # than leaving a page full of clips that belong to no session.
            summary["adopted_sessions"] = _adopt_existing_sessions(conn, wake_word)

        for stmt in _INDEXES:
            conn.execute(stmt)

        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        conn.commit()
    finally:
        conn.close()

    return summary


def _migrate_v1_to_v2(conn: sqlite3.Connection, wake_word: str) -> int:
    """Rename the v1 table, build the v2 table, and translate every row."""
    logger.info("Migrating clip database v1 -> v2 ...")

    cols = _table_columns(conn, "clips")
    if "content_hash" in cols:
        # Half-migrated (interrupted run). Nothing structural left to do.
        return 0

    conn.execute("ALTER TABLE clips RENAME TO clips_v1_backup")
    conn.execute(_CLIPS_DDL)

    rows = conn.execute("SELECT * FROM clips_v1_backup").fetchall()
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    project_root = Path.cwd()

    migrated = 0
    counts: dict[str, int] = {}

    for row in rows:
        old_label = row["label"]
        old_type = row["candidate_type"]
        new_label = map_v1_label(old_label, old_type)
        counts[new_label] = counts.get(new_label, 0) + 1

        # v1 stored absolute paths; store project-relative so packs stay portable.
        raw_path = row["audio_path"] or ""
        try:
            rel_path = str(Path(raw_path).resolve().relative_to(project_root))
        except (ValueError, OSError):
            rel_path = raw_path
        rel_path = rel_path.replace("\\", "/")

        conn.execute(
            """
            INSERT OR IGNORE INTO clips (
                clip_id, audio_path, content_hash, recorded_at, imported_at,
                source, contributor, session_id, speaker_id, device_id, wake_word,
                candidate_type, prompt, raw_peak_score, smoothed_peak_score,
                threshold, score_trace, duration_s, sample_rate, rms_dbfs,
                label, tags, label_source, labeled_at, source_pack, notes,
                legacy_label, legacy_candidate_type, stt_primary, stt_secondary
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                row["clip_id"],
                rel_path,
                None,                      # content_hash backfilled later
                row["recorded_at"],
                None,
                row["source"] or "live_microphone",
                "me",                      # everything pre-existing is the owner's
                row["session_id"],
                row["speaker_id"],
                row["device_id"],
                wake_word,
                old_type,
                None,
                row["raw_peak_score"],
                row["smoothed_peak_score"],
                row["threshold"],
                row["score_trace"],
                None,                      # duration backfilled later
                16000,
                None,
                new_label,
                "[]",
                "migrated" if old_label != "unreviewed" else None,
                now if old_label != "unreviewed" else None,
                None,
                row["notes"],
                old_label,
                old_type,
                row["stt_primary"],
                row["stt_secondary"],
            ),
        )
        migrated += 1

    conn.commit()
    logger.info("Migrated %d clips. New label distribution: %s", migrated, counts)
    return migrated


def _add_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> list[str]:
    """Add missing columns to an existing table. Idempotent."""
    existing = _table_columns(conn, table)
    added = []
    for name, definition in columns.items():
        if name in existing:
            continue
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
        added.append(name)
    if added:
        logger.info("Added columns to %s: %s", table, ", ".join(added))
    return added


def _adopt_existing_sessions(conn: sqlite3.Connection, wake_word: str) -> int:
    """Create a session row for every session_id already present on clips."""
    rows = conn.execute(
        """
        SELECT session_id,
               COALESCE(MAX(contributor), 'me')      AS contributor,
               MIN(recorded_at)                      AS started_at,
               MAX(recorded_at)                      AS ended_at,
               MAX(candidate_type)                   AS candidate_type
          FROM clips
         WHERE session_id IS NOT NULL AND session_id != ''
      GROUP BY session_id
        """
    ).fetchall()

    adopted = 0
    for row in rows:
        kind = "guided" if row["candidate_type"] == "prompted" else "live_capture"
        conn.execute(
            """
            INSERT OR IGNORE INTO sessions
                (session_id, name, kind, contributor, wake_word, started_at, ended_at, notes)
            VALUES (?,?,?,?,?,?,?,?)
            """,
            (
                row["session_id"],
                f"Recorded {(row['started_at'] or '')[:10]}".strip(),
                kind,
                row["contributor"],
                wake_word,
                row["started_at"],
                row["ended_at"],
                "Recovered from clips recorded before sessions were tracked",
            ),
        )
        adopted += 1

    if adopted:
        logger.info("Adopted %d existing recording sessions", adopted)
    return adopted


def get_meta(conn: sqlite3.Connection, key: str, default: str | None = None):
    row = conn.execute("SELECT value FROM schema_meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn: sqlite3.Connection, key: str, value) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO schema_meta(key, value) VALUES(?, ?)",
        (key, json.dumps(value) if not isinstance(value, str) else value),
    )
