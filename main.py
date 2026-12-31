import json
import multiprocessing
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from artifacts import ArtifactError, check_input, list_outputs
from job_worker import APPROVAL_SECONDS, MILESTONE_MAX_CHARS, MILESTONE_MAX_COUNT, read_packet, run_job, send_packet
from jobs import JobError, JobStore, TERMINAL, redact
from model_profiles import resolve_profile
from telegram import TelegramCallback, TelegramHandler, TelegramMessage, message_chunks

BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "config.json"
RESUME_NOTE = ("Inspect the previous job's saved outcome in read-only planning mode. "
               "Do not retry any previous action. Summarize what is known, what may already "
               "have happened, and suggest one next step for my confirmation.")
WELCOME = ("Send me a task, or attach a file and tell me what you want done. "
           "Messages sent without replying start separate jobs.\n\n"
           "Reply to a job card to steer it while it runs or follow up once it finishes. "
           "Use /jobs to find your work, or /help for all commands.")
HELP = """Send a task or attach a file with a caption to create an independent job.
/new [--profile NAME] PROMPT
/jobs · /job ID · /tokens [ID] · /profiles
Reply to a job card to steer a running job or start a linked follow-up after it finishes.
IDs can be abbreviated to 8 characters if unique in your chat.
/steer ID INSTRUCTION (next model turn) · /stop ID
/resume ID (review only) · /follow ID NEW INSTRUCTIONS
/files ID · /file ID FILENAME to receive one finished output
/settings shows modes for future jobs.
/plan or /execute, /coord or /agent: mode for future jobs."""


@dataclass
class Worker:
    owner: int
    process: object
    pipe: object
    deadline: float
    stopping: bool = False
    timed_out: bool = False
    stop_since: float | None = None
    signalled: bool = False
    closed: bool = False
    milestones: set = field(default_factory=set)
    pending: dict = field(default_factory=dict)  # nonce -> expiry, lives only in this process


def job_title(prompt, limit=80):
    title = " ".join(prompt.split())
    title = "".join(c for c in title if not unicodedata.category(c).startswith("C")) or "(untitled task)"
    return title if len(title) <= limit else title[:limit - 1].rstrip() + "…"


def describe(row, *, show_request=False):
    parts = [f'{row["status"].capitalize()} · {job_title(row["prompt"])}', f'Job {row["id"]}']
    if show_request and len(job_title(row["prompt"], 220)) > 80:
        parts.append("Request: " + job_title(row["prompt"], 220))
    parts.append(f'Model profile: {row["profile"] or "(default)"} · '
                 f'{"planning" if row["planning"] else "execution"}'
                 f'{" · coordinator" if row["coordinator"] and not row["planning"] else ""}')
    inputs = json.loads(row["inputs"])
    if inputs:
        parts.append("Inputs: " + ", ".join(inputs))
    if row["parent"]:
        parts.append(f'Follow-up to {row["parent"]}')
    if row["progress"] and row["status"] not in TERMINAL:
        parts.append("Last step: " + row["progress"])
    if row["result"]:
        parts.append(row["result"])
    if json.loads(row["outputs"]):
        parts.append(f'Outputs ({len(json.loads(row["outputs"]))}): /files {row["id"]}')
    return "\n".join(parts)


def usage_summary(row):
    if not row["reports"]:
        return "No provider usage report yet."
    def field(prefix):
        known, count = row[prefix + "_reports"], row[prefix + "_tokens"]
        if known == 0:
            return "unknown"
        return str(count) if known == row["reports"] else f"{count} (partial)"
    return f"Provider usage: {field('in')} input, {field('out')} output, {field('total')} total tokens."


class Controller:
    def __init__(self, config, tg, store, target=run_job):
        self.config = config
        self.tg = tg
        self.store = store
        self.target = target
        self.owners = set(config.get("allow_from_chat_ids", []))
        if not self.owners or any(type(owner) is not int or owner <= 0 for owner in self.owners):
            raise JobError("Set allow_from_chat_ids to your private Telegram chat ID(s).")
        self.capacity = config.get("max_running_jobs", 2)
        if type(self.capacity) is not int or not 1 <= self.capacity <= 16:
            raise JobError("max_running_jobs must be an integer from 1 to 16.")
        self.grace = config.get("job_stop_grace_seconds", 5)
        if type(self.grace) not in (int, float) or not 0 < self.grace <= 60:
            raise JobError("job_stop_grace_seconds must be greater than zero and at most 60.")
        resolve_profile(config, config.get("default_profile"))
        self.lock = store.controller_lock()
        try:
            if getattr(tg, "bot_id", None) is not None:
                self.store.bind_bot(tg.bot_id)
            self.store.recover()
        except Exception:
            self.lock.close()
            raise
        self.workers = {}
        self.ctx = multiprocessing.get_context("spawn")

    def handle(self, event):
        # poll_events validates private chat type AND sender id. Re-check configured ownership
        # here: do not trust callback_data or accept access to an id from another chat.
        if type(event.chat_id) is not int or event.chat_id not in self.owners:
            return
        with self.store.update(event.update_id) as fresh:
            if not fresh:
                return
            try:
                if isinstance(event, TelegramCallback):
                    after = lambda: self._callback(event)
                elif isinstance(event, TelegramMessage):
                    after = self._message(event)
                else:
                    raise JobError("Unsupported Telegram event.")
            except (JobError, ValueError) as exc:
                message = str(exc)
                after = lambda: self.tg.send(event.chat_id, message)
        # No SQLite transaction spans network calls. In particular, intake never becomes
        # runnable until a whole attachment is staged, even after SIGKILL.
        after()

    def _message(self, event):
        owner, text = event.chat_id, event.text.strip()
        parts = text.split(maxsplit=1)
        head, rest = (parts[0], parts[1:]) if parts else ("", [])
        cmd = head.lower() if head.startswith("/") else ""
        arg = rest[0] if rest else ""
        def reply(message):
            return lambda: self.tg.send_chunked(owner, message)
        if not cmd and event.reply_to_message_id is not None:
            row = self.store.replied_job(owner, event.reply_to_message_id)
            cmd, arg = self._reply_command(row, text, event.attachment)
        elif not cmd and not event.attachment and text.lower() in ("stop", "clear history"):
            cmd = "/stop" if text.lower() == "stop" else "/clear"
        if event.attachment and cmd not in ("", "/new", "/follow"):
            raise JobError("Attach files to a new job, with a task as the caption.")
        if cmd == "/start":
            return reply(WELCOME)
        if cmd == "/help":
            return reply(HELP)
        if cmd in ("/jobs", "/tasks"):
            active, recent = self.store.overview(owner)
            return lambda: self._show_jobs(owner, active, recent)
        if cmd == "/profiles":
            names = self.config.get("model_profiles", {})
            default = self.config.get("default_profile")
            lines = [f"Default: {default or '(base configuration)'}"]
            for name in sorted(names):
                try:
                    profile = resolve_profile(self.config, name)
                    lines.append(f'{name} · {profile.get("provider", "anthropic")} / {profile.get("model", "(default)")}')
                except ValueError:
                    lines.append(f"{name} · invalid configuration")
            return reply(redact("\n".join(lines), self.config))
        if cmd == "/settings":
            modes = self.store.modes(owner)
            mode = "planning" if modes["planning"] else "execution"
            role = "coordinator" if modes["coordinator"] else "normal agent"
            return reply(f"Future jobs: {mode}, {role}.\n/plan or /execute · /coord or /agent · /profiles")
        if cmd in ("/job", "/tokens"):
            if cmd == "/tokens" and not arg:
                recent = self.store.recent(owner, 1)
                if not recent:
                    return reply("No jobs in this chat.")
                arg = recent[0]["id"]
            arg = self.store.resolve_id(owner, arg)
            row = self.store.get(owner, arg)
            if cmd == "/tokens":
                return reply(usage_summary(row))
            return lambda: self._show_job(owner, row)
        if cmd == "/steer":
            parts = arg.split(maxsplit=1)
            if len(parts) != 2:
                raise JobError("Use /steer ID INSTRUCTION.")
            job_id = self.store.resolve_id(owner, parts[0])
            seq = self.store.steer(owner, job_id, redact(parts[1], self.config))
            return reply(f"Queued update #{seq} for {job_id}'s next model call. It may finish first; check /job {job_id}.")
        if cmd == "/stop":
            if not arg:
                return reply("Use /stop ID from /jobs to stop one job.")
            arg = self.store.resolve_id(owner, arg)
            old_status = self.store.get(owner, arg)["status"]
            if old_status in TERMINAL:
                return reply(f"Job is already {old_status}. No new action was taken.")
            status = self.store.stop(owner, arg)
            if status == "cancelled":
                return reply(f"Cancelled {arg} before it started.")
            def acknowledge_stop():
                worker = self.workers.get(arg)
                if worker and status == "stopping":
                    self._request_stop(worker)
                self.tg.send(owner, f"{arg}: {status}. A running operation may already have taken effect.")
            return acknowledge_stop
        if cmd == "/files":
            job_id = self.store.resolve_id(owner, arg)
            return lambda: self._show_files(owner, self.store.get(owner, job_id))
        if cmd == "/file":
            parts = arg.split(maxsplit=1)
            if len(parts) != 2:
                raise JobError("Use /file ID FILENAME.")
            job_id, filename = parts
            job_id = self.store.resolve_id(owner, job_id)
            row = self.store.get(owner, job_id)
            if filename not in json.loads(row["outputs"]):
                raise JobError("Not a recorded output of that job.")
            return lambda: self._deliver(owner, row, filename)
        if cmd in ("/plan", "/execute", "/coord", "/agent"):
            key = "planning" if cmd in ("/plan", "/execute") else "coordinator"
            on = cmd in ("/plan", "/coord")
            self.store.set_mode(owner, key, on)
            return reply(f"{key.capitalize()} mode {'on' if on else 'off'} for future jobs.")
        if cmd == "/clear":
            return reply("Messages sent without replying already start fresh. Existing jobs were not deleted.")
        if cmd == "/agents":
            from agents import get_manager
            return reply("Agent types: " + ", ".join(a.name for a in get_manager().list_all()))
        parent = profile = None
        if cmd in ("/follow", "/resume"):
            parts = arg.split(maxsplit=1)
            if not parts or (cmd == "/follow" and len(parts) != 2) or (cmd == "/resume" and len(parts) != 1):
                raise JobError("Use /follow ID NEW INSTRUCTIONS or /resume ID.")
            parent = self.store.resolve_id(owner, parts[0])
            text = parts[1] if cmd == "/follow" else RESUME_NOTE
        elif cmd == "/new":
            text = arg
            if arg.split(maxsplit=1)[:1] == ["--profile"]:
                parts = arg.split(maxsplit=2)
                if len(parts) < 3:
                    raise JobError("Use /new --profile NAME PROMPT.")
                _, profile, text = parts
        elif cmd:
            from skills import get_manager
            skill = get_manager().get(cmd[1:])
            if not skill:
                raise JobError("Unknown command. Send /help for job commands.")
            text = skill.expand(arg)
        if event.attachment and not text:
            raise JobError("Please attach the file again with a caption describing the task.")
        if event.attachment:
            check_input(event.attachment)
            if redact(event.attachment.name, self.config) != event.attachment.name:
                raise JobError("Rename the attachment; do not include credentials in filenames.")
        if parent and profile is None:
            profile = self.store.get(owner, parent)["profile"]
        if profile is None:
            profile = self.config.get("default_profile")
        resolve_profile(self.config, profile)  # reject unknown profiles before queueing
        text = redact(text, self.config)
        job_id = self.store.create(owner, text, profile, parent, bool(event.attachment))
        if cmd == "/resume":
            self.store.db.execute("UPDATE jobs SET planning=1, coordinator=0 WHERE id=?", (job_id,))
        def accept():
            if event.attachment:
                try:
                    if event.attachment.size is None or event.attachment.size > 1024 * 1024:
                        self.tg.send(owner, f"Receiving {event.attachment.name}… The job will queue after download.")
                    workspace = self.store.workspace(job_id)
                    workspace.mkdir(mode=0o700, parents=True)
                    name = self.tg.download_input(event, workspace)
                    self.store.staged(owner, job_id, name)
                except (ArtifactError, OSError) as exc:
                    reason = str(exc) if isinstance(exc, ArtifactError) else "Cannot save this attachment."
                    self.store.finish(job_id, "failed", reason + " No worker was started.")
                    return
            label = f"Queued follow-up to {parent[:8]}" if parent else "Queued"
            self._card(owner, job_id, f"{label} · {job_title(text)}\nJob {job_id}\n"
                       "While running, reply to steer. After it finishes, reply to start a follow-up.")
        return accept

    @staticmethod
    def _reply_command(row, text, attachment):
        job_id, status = row["id"], row["status"]
        if not attachment and text.lower() == "stop":
            return "/stop", job_id
        if not attachment and text.lower() == "clear history":
            return "/clear", ""
        if status == "running":
            if attachment:
                raise JobError("A running job only accepts text updates. Reply with the file after it finishes, "
                               "or attach it to /new PROMPT.")
            return "/steer", f"{job_id} {text}"
        if status in TERMINAL:
            if not text:
                raise JobError("Attach the file again with a caption describing the follow-up.")
            return "/follow", f"{job_id} {text}"
        if status == "stopping":
            raise JobError("This job is stopping. Reply to its result to start a follow-up.")
        raise JobError(f"This job is {status}. Reply again once it is running, or use /new PROMPT.")

    def _show_jobs(self, owner, active, recent):
        def lines(rows):
            return "\n".join(f'{r["status"]} · {job_title(r["prompt"])} · {r["id"]}' for r in rows) or "None"
        if not active and not recent:
            return self.tg.send(owner, "No jobs yet. Send a task to get started.")
        overview = f"Active ({len(active)})\n{lines(active)}\n\nRecently finished\n{lines(recent)}"
        choices = (active + recent)[:8]
        buttons = [(f'{r["id"][:8]} · {job_title(r["prompt"])}'[:60], f'job:{r["id"]}') for r in choices]
        pages = message_chunks(overview)
        for page in pages[:-1]:
            if not self.tg.send(owner, page):
                return
        # The overview refers to several jobs. Only the selected detail card can be replied to.
        self.tg.send_inline_keyboard(owner, pages[-1], buttons)

    def _card(self, owner, job_id, text, buttons=None):
        receipt = self.tg.send_inline_keyboard(owner, text, buttons or [("View job", f"job:{job_id}")])
        self.store.remember_card(owner, receipt, job_id)
        return bool(receipt)

    def _status_card(self, owner, row, detail):
        job_id = row["id"]
        terminal = row["status"] in TERMINAL
        hint = ("Reply here to start a follow-up." if terminal else
                "Reply while running to steer; after it finishes, reply to start a follow-up.")
        names = json.loads(row["outputs"])
        if terminal and (names or json.loads(row["inputs"])):
            hint += " Reattach any file needed; the follow-up gets this result, not the files."
        if len(names) == 1:
            buttons = [(f"Get {names[0]}"[:60], f"file:{job_id}:0")]
        else:
            buttons = ([("Get files", f"files:{job_id}")] if names else
                       [("All jobs", "jobs")] if terminal else [("Refresh status", f"job:{job_id}")])
        full = detail + "\n\n" + hint
        # Keep even the final page replyable without an extra message. Each
        # page carries the same job mapping if a reader replies partway through.
        pages = message_chunks(full)
        for i, page in enumerate(pages, 1):
            label = f"[{i}/{len(pages)}] " if len(pages) > 1 else ""
            if not self._card(owner, job_id, label + page, buttons):
                return False
        return True

    def _show_job(self, owner, row):
        notes = self.store.steering(owner, row["id"])
        suffix = "".join(f"\nUpdate #{n['id']}: {n['status']} · {n['instruction'][:75]}" for n in reversed(notes))
        milestone = self.store.last_milestone(row["id"]) if row["status"] not in TERMINAL else ""
        if milestone:
            suffix = "\nLatest update: " + milestone + suffix
        self._status_card(owner, row, describe(row, show_request=True) + suffix)

    def _show_files(self, owner, row):
        names = json.loads(row["outputs"])
        if not names:
            self.tg.send(owner, "No recorded outputs for this job.")
            return
        # Callback data contains a stable index into the terminal ledger, not a
        # user-controlled filename; the documented /file command works for every file.
        self.tg.send_inline_keyboard(
            owner, f'Files for {row["id"]} (showing {min(8, len(names))} of {len(names)})',
            [(f"{i+1}. {name}"[:60], f'file:{row["id"]}:{i}') for i, name in enumerate(names[:8])])
        additional = [(i, name) for i, name in enumerate(names) if i >= 8 or len(f"{i+1}. {name}") > 60]
        if additional:
            self.tg.send_chunked(owner, "Full names for other or shortened outputs (use /file ID FILENAME):\n" +
                                 "\n".join(f'/file {row["id"]} {name}' for _, name in additional))

    def _deliver(self, owner, row, filename):
        try:
            self.tg.send_output(owner, row["owner"], self.store.workspace(row["id"]), filename)
        except ArtifactError as exc:
            self.tg.send(owner, str(exc))

    def _callback(self, event):
        parts = event.data.split(":")
        action = parts[0]
        if event.data == "jobs":
            self.tg.answer_callback(event.query_id)
            self._show_jobs(event.chat_id, *self.store.overview(event.chat_id))
            return
        if action in ("job", "file", "files"):
            try:
                if len(parts) != (3 if action == "file" else 2):
                    raise JobError("Invalid job action.")
                row = self.store.get(event.chat_id, parts[1])
                if action == "file":
                    names = json.loads(row["outputs"])
                    if not re.fullmatch(r"[0-9]{1,2}", parts[2]) or int(parts[2]) >= len(names):
                        raise JobError("No such recorded output.")
                    filename = names[int(parts[2])]
            except JobError as exc:
                self.tg.answer_callback(event.query_id, str(exc))
                return
            self.tg.answer_callback(event.query_id)
            if action == "job":
                self._show_job(event.chat_id, row)
            elif action == "files":
                self._show_files(event.chat_id, row)
            else:
                self._deliver(event.chat_id, row, filename)
            return
        if len(parts) == 3 and action in ("yes", "no"):
            _, job_id, nonce = parts
            w = self.workers.get(job_id)
            if (w and w.owner == event.chat_id and not w.stopping
                and time.monotonic() < w.deadline
                and self.store.get(event.chat_id, job_id)["status"] == "running"
                and w.pending.pop(nonce, 0) > time.monotonic()):
                self._command(w, "answer", nonce=nonce, decision="approved" if action == "yes" else "denied")
                self.store.progress(job_id, "Approval answer sent" if not w.closed else "Approval answer not confirmed")
                self.tg.answer_callback(event.query_id, "Answer sent." if not w.closed else "Worker unavailable.")
                return
        self.tg.answer_callback(event.query_id, "This request is no longer available.")

    def _request_stop(self, worker):
        if not worker.stopping:
            worker.stopping = True
            worker.pending.clear()
            worker.stop_since = time.monotonic()
            self._command(worker, "stop")

    def _command(self, w, kind, **fields):
        if not w.closed:
            try:
                send_packet(w.pipe, kind, **fields)
            except (OSError, EOFError):
                w.closed = True

    def _start(self, row):
        job_id = row["id"]
        workspace = self.store.workspace(job_id)
        workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
        (workspace / "inputs").mkdir(mode=0o700, exist_ok=True)
        (workspace / "outputs").mkdir(mode=0o700, exist_ok=True)
        row["request"] = row["prompt"]
        if row["parent"]:
            previous = self.store.get(row["owner"], row["parent"])
            # Context, not a command to reconstruct tool calls. The new job has no
            # pending approvals or workspace copied from the old one.
            notes = self.store.steering(row["owner"], row["parent"])
            # Instructions not confirmed at a model checkpoint are never carried forward.
            seen = [n["instruction"][:250] for n in reversed(notes) if n["status"] == "at model checkpoint"]
            context = json.dumps({"status": previous["status"], "prompt": previous["prompt"][:1500],
                                  "updates_at_checkpoints": seen, "result": previous["result"][:3000]},
                                 ensure_ascii=False)
            row["request"] = ("Earlier job (reference only; never replay its actions):\n" + context
                              + "\nCurrent user instruction:\n" + row["prompt"])
        if json.loads(row["inputs"]):
            row["request"] += "\nAttached input filename(s), in inputs/: " + row["inputs"]
        row["request"] += "\nPlace any files for the user in outputs/ under the job workspace."
        config = {k: v for k, v in self.config.items() if k != "telegram_token"}
        resolved = resolve_profile(config, row["profile"])
        limit = resolved.get("job_limits", {}).get("max_wall_seconds")
        if limit is None:
            hours = resolved.get("session_timeout_hours") or 6
            if type(hours) not in (int, float) or not 0 < hours < float("inf"):
                raise JobError("session_timeout_hours must be a positive finite number.")
            limit = hours * 3600
        conn, child = self.ctx.Pipe()
        p = self.ctx.Process(target=self.target, args=(config, row, workspace, child),
                             name=f"openclawde-{job_id}", daemon=True)
        try:
            p.start()
        except Exception:
            conn.close()
            raise
        finally:
            child.close()
        self.workers[job_id] = Worker(row["owner"], p, conn, time.monotonic() + limit)

    def _event(self, job_id, w, msg):
        kind = msg.get("kind")
        if kind == "approval":
            nonce = str(msg.get("nonce", ""))
            if not re.fullmatch(r"[0-9a-f]{24}", nonce) or nonce in w.pending:
                return
            row = self.store.get(w.owner, job_id)
            if w.stopping or row["status"] != "running":
                self._command(w, "answer", nonce=nonce, decision="denied")
                return
            summary = (f'Approval · {job_title(row["prompt"])}\nJob {job_id} · {msg["risk"]} · {msg["tool"]}\n'
                       f'{msg["detail"]}\nApproval expires automatically (up to {APPROVAL_SECONDS}s).')
            if len(summary.encode("utf-16-le")) // 2 <= 3500 and redact(summary, self.config) == summary and self.tg.send_inline_keyboard(
                    w.owner, summary, [("Approve once", f"yes:{job_id}:{nonce}"), ("Deny", f"no:{job_id}:{nonce}")]):
                w.pending[nonce] = time.monotonic() + APPROVAL_SECONDS
                self.store.progress(job_id, "Waiting for approval")
            else:
                self._command(w, "answer", nonce=nonce, decision="unavailable")
        elif kind == "steering" and type(msg.get("id")) is int:
            self.store.steering_at_checkpoint(job_id, msg["id"])
        elif kind == "expired":
            w.pending.pop(msg.get("nonce"), None)
        elif kind == "tool" and re.fullmatch(r"[\w.-]{1,96}", str(msg.get("name", ""))):
            self.store.progress(job_id, "Tool: " + redact(msg["name"], self.config))
        elif kind == "milestone" and not w.stopping:
            text = redact(msg.get("text"), self.config).strip()
            if (not text or len(w.milestones) >= MILESTONE_MAX_COUNT or
                    any(unicodedata.category(c).startswith("C") and c not in "\n\t" for c in text)):
                return
            text = message_chunks(text, MILESTONE_MAX_CHARS)[0]
            if text not in w.milestones and self.store.milestone(w.owner, job_id, text):
                w.milestones.add(text)
                title = job_title(self.store.get(w.owner, job_id)["prompt"])
                self._card(w.owner, job_id, f"Update · {title}\nJob {job_id}\n{text}\n\nReply while running to steer.")
        elif kind == "usage":
            self.store.usage(job_id, *(msg.get(k) for k in ("input_tokens", "output_tokens", "total_tokens")))
        elif kind == "done" and msg.get("status") in TERMINAL:
            try:
                outputs = [n for n in list_outputs(self.store.workspace(job_id)) if redact(n, self.config) == n]
            except (OSError, ArtifactError):
                outputs = []
            status = msg["status"]
            result = redact(msg.get("result", ""), self.config)
            if w.timed_out:
                status, result = "limited", "Wall-time limit reached. Actions already in flight may have taken effect."
            elif w.stopping:
                status, result = "interrupted", "Stop requested. Actions already in flight may have taken effect."
            self.store.finish(job_id, status, result, outputs)
            w.pending.clear()

    def _poll_workers(self):
        for job_id, w in list(self.workers.items()):
            row = self.store.get(w.owner, job_id)
            if row["status"] == "running" and time.monotonic() >= w.deadline:
                w.timed_out = True
                with self.store.db:
                    self.store.stop(w.owner, job_id)
                row["status"] = "stopping"
            if row["status"] == "running" and not w.closed:
                for note in self.store.forward_steering(job_id):
                    self._command(w, "steer", id=note["id"], text=note["instruction"])
            if row["status"] == "stopping":
                self._request_stop(w)
            if row["status"] in TERMINAL and w.stop_since is None:
                w.stop_since = time.monotonic()  # also bound a hang after the terminal packet
            if w.stop_since is not None and w.process.is_alive():
                elapsed = time.monotonic() - w.stop_since
                if elapsed >= self.grace + 1:
                    w.process.kill()
                elif elapsed >= self.grace and not w.signalled:
                    w.process.terminate()
                    w.signalled = True
            try:
                for _ in range(128):  # a noisy worker cannot starve polling or cancellation
                    if w.closed or not w.pipe.poll():
                        break
                    self._event(job_id, w, read_packet(w.pipe))
                else:
                    continue  # drain remaining packets, including the terminal one, next tick
            except (EOFError, OSError, ValueError, KeyError):
                w.closed = True
            if not w.process.is_alive():
                # On some platforms a child can exit between poll() and is_alive().
                if not w.closed and w.pipe.poll():
                    continue
                status = "limited" if w.timed_out else "interrupted"
                if w.timed_out:
                    note = "Wall-time limit reached. Actions already in flight may have taken effect."
                else:
                    note = "Worker exited without a checkpoint. Actions may have taken effect. Nothing was replayed."
                self.store.finish(job_id, status, note)
                w.pipe.close()
                w.process.join()
                w.process.close()
                del self.workers[job_id]

    def tick(self):
        self._poll_workers()
        while len(self.workers) < self.capacity:
            row = self.store.claim()
            if not row:
                break
            if row["owner"] not in self.owners:
                self.store.finish(row["id"], "cancelled", "Owner is no longer allowed. No worker was started.")
                continue
            try:
                self._start(row)
            except (ValueError, OSError, RuntimeError):
                self.store.finish(row["id"], "failed", "Could not start worker. Check local configuration.")
        for row in self.store.notices():
            # At-most-one notification attempt: a network timeout does not prove Telegram
            # failed to deliver. /job ID always returns the authoritative result.
            self.store.mark_notice(row["id"], "attempted")
            if row["owner"] not in self.owners:
                continue
            if self._status_card(row["owner"], row, describe(row)):
                self.store.mark_notice(row["id"], "sent")

    def close(self):
        # Keep the exclusive controller lock until every child has been reaped.
        with self.store.db:
            for job_id, worker in self.workers.items():
                self.store.stop(worker.owner, job_id)
        while self.workers:
            self._poll_workers()
            if self.workers:
                time.sleep(.025)
        self.store.recover()
        self.lock.close()
        self.store.db.close()


def main():
    try:
        with CONFIG_FILE.open(encoding="utf-8") as f:
            config = json.load(f)
    except FileNotFoundError:
        raise SystemExit("Copy config.example.json to config.json, then set your Telegram and model settings.") from None
    except (OSError, ValueError):
        raise SystemExit("Cannot read config.json. Check its permissions and JSON syntax.") from None
    if not isinstance(config, dict):
        raise SystemExit("config.json must contain a JSON object; see config.example.json.")
    owners = config.get("allow_from_chat_ids")
    if not isinstance(owners, list) or not owners or any(type(owner) is not int or owner <= 0 for owner in owners):
        raise SystemExit("Set allow_from_chat_ids to your private chat ID(s). See examples/pair_telegram.py.")
    token = config.get("telegram_token", "")
    if not isinstance(token, str) or not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token):
        raise SystemExit("Set telegram_token in config.json to the bot token from @BotFather.")
    tg = TelegramHandler(token, config["allow_from_chat_ids"], proxy=config.get("telegram_proxy"))
    if tg.bot_id is None:
        raise SystemExit("Could not connect to the configured Telegram bot. Check its token and network/proxy; no jobs were started.")
    state_dir = Path(config.get("job_state_dir", BASE_DIR / ".openclawde"))
    store = JobStore(state_dir)
    try:
        app = Controller(config, tg, store)
    except Exception:
        store.db.close()
        raise
    try:
        while True:
            app.tick()
            for event in tg.poll_events():
                app.handle(event)
            time.sleep(config.get("poll_interval", 1))
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()
