"""Spawn target. Do not import agent, tools or anything that selects paths at module scope."""
import json
import multiprocessing
import os
from pathlib import Path
import secrets
import threading
import time
import unicodedata

from jobs import MAX_RESULT, MAX_STEERING, MAX_STEER_LENGTH, redact
from model_profiles import BudgetExceeded, resolve_profile

APPROVAL_SECONDS = 90
MILESTONE_MAX_CHARS = 600
MILESTONE_MAX_COUNT = 8
MILESTONE_INTERVAL = 10


def send_packet(pipe, kind, **fields):
    pipe.send_bytes(json.dumps({"kind": kind, **fields}).encode("utf-8"))


def read_packet(pipe):
    return json.loads(pipe.recv_bytes(256_000).decode("utf-8"))


def approval_preview(inputs):
    """Readable JSON without invisible controls or bidi formatting in the approval UI."""
    text = json.dumps(inputs, ensure_ascii=False, sort_keys=True, separators=(", ", ": "))
    return "".join(json.dumps(c, ensure_ascii=True)[1:-1] if unicodedata.category(c).startswith("C")
                   else c for c in text)


class MilestoneGate:
    """Bound explicit status messages; never stream model internals or send secrets."""

    def __init__(self, config, emit, stopped, clock=time.monotonic):
        self.config = config
        self.emit = emit
        self.stopped = stopped
        self.clock = clock
        self.lock = threading.Lock()
        self.count = 0
        self.last = None

    def report(self, text):
        if not isinstance(text, str) or not text.strip():
            return "No progress update queued: empty or invalid text."
        text = text.strip()
        if any(unicodedata.category(c).startswith("C") and c not in "\n\t" for c in text):
            return "No progress update queued: invisible control characters are not permitted."
        if len(text.encode("utf-16-le")) // 2 > MILESTONE_MAX_CHARS:
            return "No progress update queued: keep it under 600 characters."
        if redact(text, self.config) != text:
            return "No progress update queued: remove sensitive data."
        with self.lock:
            if self.stopped():
                return "No progress update queued: job is stopping."
            now = self.clock()
            if self.count >= MILESTONE_MAX_COUNT or (self.last is not None and now - self.last < MILESTONE_INTERVAL):
                return "No progress update queued: report only meaningful milestones (at most 8 per job, 10 seconds apart)."
            try:
                self.emit("milestone", text=text)
            except (EOFError, OSError):
                return "No progress update queued: controller unavailable."
            self.count += 1
            self.last = now
            return "Progress queued for this job's owner (delivery is not confirmed)."


def run_job(config, job, workspace, pipe):
    workspace = Path(workspace).resolve()
    state = workspace.parent / "state"
    os.environ["OPENCLAWDE_STATE_DIR"] = str(state)
    os.environ["OPENCLAWDE_WORKSPACE"] = str(workspace)
    state.mkdir(mode=0o700, exist_ok=True)
    os.chdir(workspace)
    writer = threading.Lock()
    condition = threading.Condition()
    waiting = {}
    stopped = threading.Event()
    parent = multiprocessing.parent_process()
    steering = []

    def watch_controller():
        # A crashed controller cannot escalate a stuck SDK call itself. Its sentinel
        # is owned by multiprocessing (unlike a PID it cannot be reused). The listener
        # also observes EOF and cancels cooperatively; this is the bounded last resort.
        parent.join()
        stopped.set()
        with condition:
            condition.notify_all()
        # The watchdog itself is daemonized and cannot hold normal exit open. If
        # any non-daemon SDK thread still holds the process, do not leave it orphaned.
        threading.Event().wait(config.get("job_stop_grace_seconds", 5))
        os._exit(75)

    if parent is not None:
        threading.Thread(target=watch_controller, name="parent-watch", daemon=True).start()

    def emit(kind, **fields):
        # The runtime can call both handlers from parallel tool workers.
        with writer:
            send_packet(pipe, kind, **fields)

    try:
        resolved = resolve_profile(config, job["profile"])
        import tools
        import coordinator
        from agent import Agent

        tools.set_planning_mode(bool(job["planning"]))
        coordinator.set_coordinator_mode(bool(job["coordinator"]))

        def listen():
            while not stopped.is_set():
                try:
                    if parent is not None and not parent.is_alive():
                        break
                    if not pipe.poll(0.25):
                        continue
                    msg = read_packet(pipe)
                    if msg["kind"] == "stop":
                        break
                    if msg["kind"] == "steer":
                        seq, text = msg.get("id"), msg.get("text")
                        with condition:
                            if (type(seq) is int and isinstance(text, str) and 0 < len(text) <= MAX_STEER_LENGTH
                                    and len(steering) < MAX_STEERING):
                                steering.append((seq, text))
                    if msg["kind"] == "answer":
                        with condition:
                            if msg["nonce"] in waiting:
                                waiting[msg["nonce"]] = msg["decision"]
                                condition.notify_all()
                except (EOFError, OSError, ValueError, KeyError):
                    break
            stopped.set()
            tools.cancel()
            with condition:
                condition.notify_all()

        def permission(name, inputs, risk):
            if stopped.is_set() or tools.is_cancelled():
                return "denied"
            detail = approval_preview(inputs)
            # Never ask for approval of truncated/hidden instructions. A large write
            # must instead be split into small reviewable changes.
            if len(detail.encode("utf-16-le")) // 2 > 2900:
                return "too_large"
            raw = json.dumps(inputs, ensure_ascii=False, sort_keys=True)
            if redact(detail, config) != detail or redact(raw, config) != raw:
                return "redacted"
            nonce = secrets.token_hex(12)
            with condition:
                waiting[nonce] = None
            try:
                emit("approval", nonce=nonce, tool=name, risk=str(getattr(risk, "value", risk)),
                     detail=detail)
                with condition:
                    condition.wait_for(lambda: waiting[nonce] is not None or stopped.is_set(),
                                       timeout=APPROVAL_SECONDS)
                    if stopped.is_set():
                        return "denied"
                    return waiting[nonce] or "expired"
            finally:
                with condition:
                    del waiting[nonce]
                emit("expired", nonce=nonce)

        def take_steering():
            with condition:
                batch = steering[:]
                steering.clear()
                return batch

        def progress(kind, data):
            # Only transmit public counters/tool names. Never serialize model thinking or tool payloads.
            if kind == "steering":
                emit("steering", id=data["id"])
            elif kind == "tool":
                emit("tool", name=str(data.get("name", ""))[:96])
            elif kind == "usage":
                emit("usage", **{k: data.get(k) for k in ("input_tokens", "output_tokens", "total_tokens")})

        threading.Thread(target=listen, name="job-control", daemon=True).start()
        agent = Agent(resolved)
        agent._permission_handler = permission
        agent._event_handler = progress
        agent._take_steering = take_steering
        agent._progress_update = MilestoneGate(
            config, emit, lambda: stopped.is_set() or tools.is_cancelled()).report
        if stopped.is_set():
            emit("done", status="interrupted", result="Stopped before the first model call.")
            return
        response = agent.respond(job["request"])
        background_ok = tools.agent_tool.wait_for_background()
        reason = getattr(agent, "last_exit_reason", "error")
        if stopped.is_set() or tools.is_cancelled() or reason in ("aborted", "interrupted"):
            status = "interrupted"
            response = "Stopped at a checkpoint. Actions already in flight may have taken effect."
        elif not background_ok:
            status, response = "failed", "A background worker did not finish successfully."
        elif reason == "end_turn":
            status = "succeeded"
            if tools.get_continuation():
                status = "limited"
                response += "\nContinuation requested; use /follow with the next step."
        elif reason in {"max_turns", "budget", "budget_exceeded", "limited", "blocked", "stuck"}:
            status = "limited"
        else:
            status = "failed"
            # Provider exceptions sometimes echo a request or key; do not store or forward them.
            response = "The provider or runtime could not finish this job."
        emit("done", status=status, result=redact(response, config)[:MAX_RESULT])
    except BudgetExceeded as exc:
        emit("done", status="limited", result=str(exc))
    except Exception as exc:
        emit("done", status="failed", result=f"Job failed ({type(exc).__name__}); inspect local configuration.")
    finally:
        stopped.set()
        pipe.close()
