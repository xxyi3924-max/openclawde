"""Try the managed-job flow without model keys or a Telegram account.

From the repository root:
    python -m examples.offline_demo
    python -m examples.offline_demo --html demo.html
"""
import argparse
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
from statistics import mean
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

from artifacts import Attachment, read_output, save_input
from jobs import JobStore
from main import Controller
from telegram import TelegramCallback, TelegramMessage
from examples.demo_preview import Interaction, render_preview

OWNER = 1001
SAMPLES = {
    "temperatures.csv": b"sample,phase,temperature\nA,warm-up,34\nB,steady,22\nC,steady,24\nD,steady,26\n",
    "project.md": (
        b"# Build a pocket weather station\n\n"
        b"- Save the raw CSV after each run\n"
        b"- Record the ambient conditions\n"
        b"- Label warm-up samples\n"
    ),
}
DEMO_NOTICE = "OFFLINE DEMO · synthetic files, scripted model, simulated Telegram. No external requests."


def scripted_worker(config, job, workspace, pipe):
    """Fake the model only, not the Agent, local tools, process or job manager."""
    workspace = Path(workspace)
    os.environ["OPENCLAWDE_STATE_DIR"] = str(workspace.parent / "state")
    os.environ["OPENCLAWDE_WORKSPACE"] = str(workspace)
    # The replay should read like a chat. Suppress informational worker logs in
    # this demo only; real jobs retain their normal diagnostics.
    # A demo must not load the viewer's hooks, MCP servers or custom skills.
    # Keep bundled examples, but isolate every operator integration in this process.
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet), \
            patch("hooks._cache", {}), patch("mcp_manager.load_mcp"), \
            patch("skills._USER_SKILLS_DIR", workspace / "no-user-skills"), \
            patch("skills._LOCAL_SKILLS_DIR", workspace / "no-local-skills"), \
            patch("agents._USER_DIR", workspace / "no-user-agents"):
        _run_script(config, job, workspace, pipe)


def _run_script(config, job, workspace, pipe):
    import agent as runtime
    from job_worker import run_job
    from provider_adapters import OpenAIAdapter, ParsedResponse, ToolCall

    filename = json.loads(job["inputs"])[0]
    follow_up = bool(job["parent"])
    phase = 0
    report = output_name = summary = ""
    usage = SimpleNamespace(prompt_tokens=40, completion_tokens=15, total_tokens=55)

    def tool_response(name, inputs):
        tc = ToolCall(f"demo-{phase}", name, inputs)
        raw = SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(id=tc.id, function=SimpleNamespace(
                name=name, arguments=json.dumps(inputs)))])
        return ParsedResponse("tool_use", "", None, [tc], usage, raw)

    def model(self, client, name, system, tools, messages):
        nonlocal phase, report, output_name, summary
        phase += 1
        if phase == 1:
            if follow_up and ("Earlier job (reference only" not in job["request"]
                              or "26.5" not in job["request"]):
                raise RuntimeError("Missing earlier job context")
            return tool_response("read_file", {"path": f"inputs/{filename}", "start_line": 1, "end_line": 10})
        result = next(m["content"] for m in reversed(messages) if m.get("role") == "tool")
        if phase == 2:
            # Use the actual tool output, not a canned answer disconnected from the input.
            text = "\n".join(line.split(": ", 1)[1] for line in result.splitlines()
                             if line.split(": ", 1)[0].isdigit())
            if filename.endswith(".csv"):
                records = list(csv.DictReader(io.StringIO(text)))
                values = [float(row["temperature"]) for row in records
                          if not follow_up or row["phase"] != "warm-up"]
                title = "Steady-state temperatures" if follow_up else "Temperature summary"
                output_name = "steady-state.md" if follow_up else "temperature.md"
                report = (f"# {title}\n\nSamples: {len(values)}\n"
                          f"Mean: {mean(values):.1f} °C\n"
                          f"Range: {min(values):g}–{max(values):g} °C\n")
                summary = (f"{len(values)} readings · average {mean(values):.1f} °C. "
                           + ("Warm-up excluded." if follow_up else "Includes the warm-up reading."))
                progress = (f"Read {len(records)} sensor readings. "
                            + ("Excluded the warm-up row as requested." if follow_up
                               else "One is marked warm-up; including it in the first summary."))
            else:
                items = [line[2:] for line in text.splitlines() if line.startswith("- ")]
                output_name = "checklist.md"
                report = "# Next experiment\n\n" + "\n".join(f"- [ ] {item}" for item in items) + "\n"
                summary = f"Your next experiment has a {len(items)}-step checklist, ready to use."
                progress = f"Found {len(items)} practical notes. Turning them into a reusable checklist."
            return tool_response("send_message", {"message": progress})
        if phase == 3:
            return tool_response("write_file", {"path": f"outputs/{output_name}", "content": report})
        return ParsedResponse("end_turn", summary if "Written" in result else "Report not written.",
                              None, [], usage)

    with patch.object(runtime, "OpenAI", return_value=SimpleNamespace()), \
            patch.object(OpenAIAdapter, "call", model):
        run_job(config, job, workspace, pipe)


class DemoTelegram:
    """One simulated owner with recorded messages, real job-card receipts and buttons."""
    def __init__(self):
        self.approvals = []
        self.outputs = []
        self.controls = {}
        self.interactions = []
        self.update = 0
        self.message_id = 0

    def record(self, kind, text, *, buttons=(), attachment="", reply=""):
        self.interactions.append(Interaction(kind, text, buttons, attachment, reply))
        print(f"\n[{kind}] {text}", flush=True)
        if attachment:
            print(f"  📎 {attachment}", flush=True)
        if reply:
            print(f"  ↳ Reply to: {reply}", flush=True)
        if buttons:
            print("  " + "   ".join(f"[{label}]" for label in buttons), flush=True)

    def send(self, chat, text):
        self.record("Openclawde", text)
        return True

    send_chunked = send

    def send_inline_keyboard(self, chat, text, buttons):
        self.message_id += 1
        is_approval = any(data.startswith("yes:") for _, data in buttons)
        self.record("Approval required" if is_approval else "Openclawde", text,
                    buttons=tuple(label for label, _ in buttons))
        for label, data in buttons:
            self.controls[data] = (self.message_id, label, text)
            if data.startswith("yes:"):
                self.approvals.append(data)
        return self.message_id

    def answer_callback(self, query_id, text=""):
        if text:
            self.record("Confirmation", text)
        return True

    def download_input(self, event, workspace):
        return save_input(workspace, event.attachment, [SAMPLES[event.attachment.name]])

    def send_output(self, chat, owner, workspace, name):
        if chat != owner:
            raise RuntimeError("Unexpected owner")
        data = read_output(workspace, name)
        self.outputs.append((name, data))
        self.record("Delivered file", data.decode("utf-8").strip(), attachment=name)

    def message(self, app, prompt, filename, *, reply_to=None, reply=""):
        self.update += 1
        self.record("You", prompt, attachment=filename, reply=reply)
        mime = "text/csv" if filename.endswith(".csv") else "text/markdown"
        app.handle(TelegramMessage(self.update, OWNER, prompt,
                   Attachment("offline-demo-file", filename, len(SAMPLES[filename]), mime),
                   reply_to_message_id=reply_to))

    def tap(self, app, action):
        self.update += 1
        _, label, _ = self.controls[action]
        self.record("You", f"Tap: {label}")
        app.handle(TelegramCallback(self.update, OWNER, action, f"demo-{self.update}"))

    def retrieve(self, app, row, expected_name):
        action = f"file:{row['id']}:0"
        # The single-file shortcut skips the chooser. The normal list flow is
        # still supported and exercised if a job has a list button instead.
        if action not in self.controls:
            self.tap(app, f"files:{row['id']}")
        self.tap(app, action)
        actual_name, data = self.outputs[-1]
        if actual_name != expected_name:
            raise RuntimeError(f"Expected {expected_name}, received {actual_name}")
        return data

    def result_card(self, row):
        # Both file-list and direct-download buttons carry the actual job ID.
        for action in (f"file:{row['id']}:0", f"files:{row['id']}"):
            if action in self.controls:
                mid, _, text = self.controls[action]
                return mid, text
        raise RuntimeError("Missing result card")


def wait_for_jobs(app, tg, store, count):
    until = time.monotonic() + 30
    while time.monotonic() < until:
        app.tick()
        while tg.approvals:
            # ONLY this local fixture automatically approves synthetic report writes.
            tg.tap(app, tg.approvals.pop(0))
        if not app.workers:
            break
        time.sleep(.025)
    rows = store.recent(OWNER, count + 1)
    if len(rows) != count or app.workers or any(row["status"] != "succeeded" for row in rows):
        raise RuntimeError("Demo jobs did not finish successfully.")
    return rows


def run_demo():
    print(DEMO_NOTICE, flush=True)
    config = {"allow_from_chat_ids": [OWNER], "max_running_jobs": 2, "provider": "openai",
              "model": "gpt-4o-mini", "openai_api_key": "offline-test-key", "dream_enabled": False,
              "job_limits": {"max_model_calls": 6, "max_tool_calls": 4, "max_wall_seconds": 30}}
    with tempfile.TemporaryDirectory(prefix="openclawde-demo-") as root:
        tg = DemoTelegram()
        store = JobStore(root)
        app = Controller(config, tg, store, target=scripted_worker)
        try:
            tg.message(app, "Summarize the sensor readings.", "temperatures.csv")
            tg.message(app, "Turn my experiment notes into a checklist.", "project.md")
            rows = wait_for_jobs(app, tg, store, 2)
            original = next(row for row in rows if row["prompt"] == "Summarize the sensor readings.")
            checklist = next(row for row in rows if row["id"] != original["id"])
            reply_id, reply_text = tg.result_card(original)
            first = tg.retrieve(app, original, "temperature.md")
            second = tg.retrieve(app, checklist, "checklist.md")
            # Reattach explicitly: a linked job inherits context, never the old files.
            tg.message(app, "Exclude the warm-up reading and recalculate.", "temperatures.csv",
                       reply_to=reply_id, reply="\n".join(reply_text.splitlines()[:2]))
            rows = wait_for_jobs(app, tg, store, 3)
            follow_up = next(row for row in rows if row["parent"] == original["id"])
            third = tg.retrieve(app, follow_up, "steady-state.md")
            if ("Mean: 26.5" not in first.decode("utf-8") or
                    b"- [ ] Label warm-up samples" not in second or
                    "Mean: 24.0" not in third.decode("utf-8") or len(tg.outputs) != 3):
                raise RuntimeError("Unexpected demo artifacts.")
            for marker in ("One is marked warm-up", "Found 3 practical notes", "Excluded the warm-up row"):
                if not any(marker in event.text for event in tg.interactions
                           if event.kind == "Openclawde"):
                    raise RuntimeError("Missing milestone card.")
        finally:
            app.close()

    print("\nPASS · two independent jobs, one linked follow-up, three downloaded reports.", flush=True)
    return tg.interactions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="Save a self-contained, read-only replay of this demonstration.")
    args = parser.parse_args()
    interactions = run_demo()
    if args.html:
        args.html.write_text(render_preview(interactions), encoding="utf-8")
        print(f"Preview: {args.html}")


if __name__ == "__main__":
    main()
