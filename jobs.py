"""Small, single-controller job ledger. Telegram is a client, not the source of truth."""
from contextlib import contextmanager
import json
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path

TERMINAL = {"succeeded", "failed", "cancelled", "interrupted", "limited"}
MAX_PROMPT = 16_000
MAX_RESULT = 16_000
MAX_STEERING = 8
MAX_STEER_LENGTH = 1000


class JobError(ValueError):
    pass


def redact(text, config):
    """Do not put configured credentials or common pasted bearer tokens in the ledger."""
    if not isinstance(text, str):
        return ""
    def walk(obj):
        for key, value in obj.items():
            if isinstance(value, dict):
                yield from walk(value)
            elif isinstance(value, str) and re.search(r"(api.?key|token|secret|password)", key, re.I):
                if len(value) >= 4:
                    yield value
    for value in sorted(set(walk(config)), key=len, reverse=True):
        text = text.replace(value, "[redacted]")
    text = re.sub(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9~._+/=-]+", r"\1 [redacted]", text)
    text = re.sub(r"(://)[^/\s@]+:[^/\s@]+@", r"\1[redacted]@", text)
    text = re.sub(r"""(?i)(\b(?:api[_-]?key|password|access[_-]?token)\b["']?\s*[:=]\s*)"""
                  r"""(?:"[^"]*"|'[^']*'|[^\s,}&]+)""", r"\1[redacted]", text)
    return re.sub(r"\b(?:sk-[\w-]{12,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[\w]{16,}|"
                  r"hf_[A-Za-z0-9]{18,}|\d{6,12}:[\w-]{23,})", "[redacted]", text)


class JobStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name == "posix" and self.root.stat().st_mode & 0o077:
            raise JobError("Choose a private job_state_dir (mode 0700).")
        self.db = sqlite3.connect(self.root / "jobs.sqlite3")
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, owner INTEGER NOT NULL, parent TEXT, session TEXT NOT NULL,
                prompt TEXT NOT NULL, profile TEXT, planning INTEGER NOT NULL, coordinator INTEGER NOT NULL,
                status TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL,
                result TEXT NOT NULL DEFAULT '', inputs TEXT NOT NULL DEFAULT '[]',
                outputs TEXT NOT NULL DEFAULT '[]', progress TEXT NOT NULL DEFAULT '',
                in_tokens INTEGER NOT NULL DEFAULT 0, out_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0, reports INTEGER NOT NULL DEFAULT 0,
                in_reports INTEGER NOT NULL DEFAULT 0, out_reports INTEGER NOT NULL DEFAULT 0,
                total_reports INTEGER NOT NULL DEFAULT 0,
                notice TEXT NOT NULL DEFAULT '', notice_at REAL
            );
            CREATE INDEX IF NOT EXISTS job_queue ON jobs(status, created);
            CREATE INDEX IF NOT EXISTS owner_jobs ON jobs(owner, created);
            CREATE TABLE IF NOT EXISTS steering (
                id INTEGER PRIMARY KEY, job TEXT NOT NULL, instruction TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued'
            );
            CREATE INDEX IF NOT EXISTS steering_job ON steering(job,status);
            CREATE TABLE IF NOT EXISTS updates (id INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS bot_identity (slot INTEGER PRIMARY KEY CHECK(slot=1), bot_id TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS job_cards (
                owner INTEGER NOT NULL, message_id INTEGER NOT NULL, job TEXT NOT NULL,
                PRIMARY KEY(owner, message_id)
            );
            CREATE TABLE IF NOT EXISTS milestones (job TEXT PRIMARY KEY, text TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS modes (
                owner INTEGER PRIMARY KEY, planning INTEGER NOT NULL DEFAULT 0,
                coordinator INTEGER NOT NULL DEFAULT 0
            );
        """)

    def controller_lock(self):
        # Separate database: hold this transaction for the controller's lifetime, not each job.
        lock = sqlite3.connect(self.root / "controller.sqlite3", timeout=0)
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            lock.close()
            raise JobError("Another controller is using this state directory.") from exc
        return lock

    def bind_bot(self, bot_id):
        # Update IDs, private message IDs, and queued Telegram deliveries must
        # not be reused by another bot, even when its owner is the same person.
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO bot_identity VALUES (1,?)", (bot_id,))
            if self.db.execute("SELECT bot_id FROM bot_identity").fetchone()[0] != bot_id:
                raise JobError("This job_state_dir belongs to another Telegram bot. Choose a separate directory.")

    @contextmanager
    def update(self, update_id):
        """All state changes for a Telegram update commit with the deduplication key."""
        with self.db:
            inserted = self.db.execute("INSERT OR IGNORE INTO updates VALUES (?)", (update_id,))
            yield bool(inserted.rowcount)

    def recover(self):
        with self.db:
            self.db.execute("UPDATE steering SET status='not sent' WHERE status='queued'")
            self.db.execute("UPDATE steering SET status='unconfirmed' WHERE status='forwarded'")
            self.db.execute("""UPDATE jobs SET status='interrupted', result=?, updated=?
                               WHERE status IN ('running','stopping','staging')""",
                            ("Controller stopped; previous actions may already have happened. Nothing was replayed.", time.time()))

    def workspace(self, job_id):
        if not re.fullmatch(r"[0-9a-f]{16}", job_id):
            raise JobError("Invalid job ID.")
        return self.root / "jobs" / job_id / "workspace"

    def get(self, owner, job_id):
        row = self.db.execute("SELECT * FROM jobs WHERE owner=? AND id=?", (owner, job_id)).fetchone()
        if row is None:
            raise JobError("No such job in this chat.")
        return dict(row)

    def remember_card(self, owner, message_id, job_id):
        # A bool from a legacy transport reports delivery, not a Telegram message ID.
        if type(message_id) is int and 0 < message_id < 2**63:
            with self.db:
                self.db.execute("""INSERT OR IGNORE INTO job_cards(owner,message_id,job)
                    SELECT owner,?,id FROM jobs WHERE owner=? AND id=?""", (message_id, owner, job_id))

    def replied_job(self, owner, message_id):
        if type(message_id) is int and 0 < message_id < 2**63:
            row = self.db.execute("""SELECT jobs.* FROM job_cards c JOIN jobs
                ON jobs.id=c.job AND jobs.owner=c.owner WHERE c.owner=? AND c.message_id=?""",
                (owner, message_id)).fetchone()
            if row is not None:
                return dict(row)
        raise JobError("That message isn't a job card in this chat. Reply to a job card or use /new PROMPT.")

    def resolve_id(self, owner, reference):
        """Resolve a full ID or an unambiguous owner-local prefix (at least 8 hex digits)."""
        if not re.fullmatch(r"[0-9a-fA-F]{8,16}", reference):
            raise JobError("Use at least the first 8 characters of a job ID from /jobs.")
        reference = reference.lower()
        rows = self.db.execute(
            "SELECT id FROM jobs WHERE owner=? AND id LIKE ? LIMIT 2",
            (owner, reference + "%")).fetchall()
        if not rows:
            raise JobError("No such job in this chat.")
        if len(rows) > 1:
            raise JobError("More than one job matches that prefix. Use the full job ID.")
        return rows[0]["id"]

    def overview(self, owner, recent_limit=8):
        """Keep every active job visible, above a bounded terminal history."""
        active = self.db.execute("""SELECT * FROM jobs WHERE owner=?
            AND status IN ('staging','queued','running','stopping')
            ORDER BY CASE status WHEN 'running' THEN 0 WHEN 'stopping' THEN 0 ELSE 1 END,
            created, rowid""", (owner,))
        recent = self.db.execute("""SELECT * FROM jobs WHERE owner=?
            AND status NOT IN ('staging','queued','running','stopping')
            ORDER BY updated DESC, rowid DESC LIMIT ?""", (owner, recent_limit))
        return [dict(r) for r in active], [dict(r) for r in recent]

    def modes(self, owner):
        row = self.db.execute("SELECT planning,coordinator FROM modes WHERE owner=?", (owner,)).fetchone()
        return dict(row) if row else {"planning": 0, "coordinator": 0}

    def recent(self, owner, limit=12):
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM jobs WHERE owner=? ORDER BY created DESC, rowid DESC LIMIT ?", (owner, limit))]

    def set_mode(self, owner, key, on):
        if key not in {"planning", "coordinator"}:
            raise ValueError("Invalid mode.")
        self.db.execute("INSERT OR IGNORE INTO modes(owner) VALUES (?)", (owner,))
        self.db.execute(f"UPDATE modes SET {key}=? WHERE owner=?", (on, owner))

    def create(self, owner, prompt, profile=None, parent=None, staging=False):
        if not prompt.strip() or len(prompt) > MAX_PROMPT:
            raise JobError(f"Use a nonempty prompt of at most {MAX_PROMPT} characters.")
        mode = self.db.execute("SELECT planning,coordinator FROM modes WHERE owner=?", (owner,)).fetchone()
        parent_row = self.get(owner, parent) if parent else None
        if parent_row and parent_row["status"] not in TERMINAL:
            raise JobError("That job is still active. Wait for it to finish before following up.")
        job_id = secrets.token_hex(8)
        now = time.time()
        self.db.execute("""INSERT INTO jobs(id, owner, parent, session, prompt, profile,
                        planning, coordinator, status, created, updated) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (job_id, owner, parent, parent_row["session"] if parent else job_id, prompt,
                         profile if profile is not None or not parent else parent_row["profile"],
                         *(mode or (0, 0)), "staging" if staging else "queued", now, now))
        return job_id

    def steer(self, owner, job_id, instruction):
        if self.get(owner, job_id)["status"] != "running":
            raise JobError("Use /steer only while the job is running.")
        if not instruction or len(instruction) > MAX_STEER_LENGTH:
            raise JobError(f"Limit the instruction to {MAX_STEER_LENGTH} characters.")
        pending = self.db.execute("""SELECT COUNT(*) FROM steering WHERE job=?
            AND status IN ('queued','forwarded')""", (job_id,)).fetchone()[0]
        if pending >= MAX_STEERING:
            raise JobError("Too many pending instructions; wait for the next model turn.")
        return self.db.execute("INSERT INTO steering(job,instruction) VALUES(?,?)",
                               (job_id, instruction)).lastrowid

    def steering(self, owner, job_id):
        self.get(owner, job_id)
        return self.db.execute("SELECT * FROM steering WHERE job=? ORDER BY id DESC LIMIT 8",
                               (job_id,)).fetchall()

    def forward_steering(self, job_id):
        # Mark before IPC. Never retry unacknowledged instructions after a crash.
        with self.db:
            rows = self.db.execute("SELECT * FROM steering WHERE job=? AND status='queued' ORDER BY id",
                                   (job_id,)).fetchall()
            if rows:
                self.db.execute("UPDATE steering SET status='forwarded' WHERE job=? AND status='queued'", (job_id,))
            return rows

    def steering_at_checkpoint(self, job_id, seq):
        with self.db:
            self.db.execute("UPDATE steering SET status='at model checkpoint' WHERE job=? AND id=? AND status='forwarded'",
                            (job_id, seq))

    def staged(self, owner, job_id, filename):
        with self.db:
            self.db.execute("""UPDATE jobs SET status='queued', inputs=?, updated=?
                               WHERE owner=? AND id=? AND status='staging'""",
                            (json.dumps([filename]), time.time(), owner, job_id))

    def claim(self):
        with self.db:
            row = self.db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created,rowid LIMIT 1").fetchone()
            if row is None:
                return None
            self.db.execute("UPDATE jobs SET status='running', updated=? WHERE id=?", (time.time(), row["id"]))
            return self.get(row["owner"], row["id"])

    def stop(self, owner, job_id):
        row = self.get(owner, job_id)
        status = row["status"]
        if status in {"queued", "staging"}:
            self.db.execute("UPDATE jobs SET status='cancelled', updated=? WHERE id=?", (time.time(), job_id))
        elif status == "running":
            self.db.execute("UPDATE jobs SET status='stopping', updated=? WHERE id=?", (time.time(), job_id))
        return self.get(owner, job_id)["status"]

    def progress(self, job_id, label):
        with self.db:
            self.db.execute("""UPDATE jobs SET progress=?, updated=? WHERE id=? AND status IN ('running','stopping')""",
                            (label[:128], time.time(), job_id))

    def milestone(self, owner, job_id, text):
        """Record a distinct public update before its one delivery attempt."""
        with self.db:
            return bool(self.db.execute("""INSERT INTO milestones(job,text)
                SELECT id,? FROM jobs WHERE owner=? AND id=? AND status='running'
                ON CONFLICT(job) DO UPDATE SET text=excluded.text WHERE text<>excluded.text""",
                (text, owner, job_id)).rowcount)

    def last_milestone(self, job_id):
        row = self.db.execute("SELECT text FROM milestones WHERE job=?", (job_id,)).fetchone()
        return row["text"] if row else ""

    def usage(self, job_id, input_count, output_count, total):
        counts = (input_count, output_count, total)
        if not all(n is None or (type(n) is int and 0 <= n < 2**42) for n in counts):
            return
        with self.db:
            self.db.execute("""UPDATE jobs SET reports=reports+1, in_reports=in_reports+?,
                out_reports=out_reports+?, total_reports=total_reports+?, in_tokens=in_tokens+?,
                out_tokens=out_tokens+?, total_tokens=total_tokens+?, updated=?
                WHERE id=? AND status IN ('running','stopping')""",
                (*(n is not None for n in counts), *(n or 0 for n in counts), time.time(), job_id))

    def finish(self, job_id, status, result, outputs=()):
        if status not in TERMINAL:
            raise ValueError("Invalid terminal status.")
        with self.db:
            self.db.execute("UPDATE steering SET status='not sent' WHERE job=? AND status='queued'", (job_id,))
            self.db.execute("UPDATE steering SET status='unconfirmed' WHERE job=? AND status='forwarded'", (job_id,))
            self.db.execute("""UPDATE jobs SET status=?, result=?, outputs=?, updated=?
                               WHERE id=? AND status IN ('staging','running','stopping')""",
                            (status, result[:MAX_RESULT], json.dumps(list(outputs)), time.time(), job_id))

    def notices(self):
        return [dict(r) for r in self.db.execute("""SELECT * FROM jobs
            WHERE status NOT IN ('staging','queued','running','stopping') AND notice='' ORDER BY updated LIMIT 16""")]

    def mark_notice(self, job_id, state):
        with self.db:
            self.db.execute("UPDATE jobs SET notice=?, notice_at=? WHERE id=?", (state, time.time(), job_id))
