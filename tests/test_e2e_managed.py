"""Exercise the real worker, Agent loop and file tools with an offline model."""
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from job_worker import read_packet, send_packet


def fake_worker(config, job, workspace, pipe):
    # Match the production worker's early path selection; never import agent or
    # its tool modules in the controller before the spawn boundary.
    workspace = Path(workspace)
    os.environ["OPENCLAWDE_STATE_DIR"] = str(workspace.parent / "state")
    os.environ["OPENCLAWDE_WORKSPACE"] = str(workspace)
    from job_worker import run_job
    import agent as agent_module
    from provider_adapters import OpenAIAdapter, ParsedResponse, ToolCall

    turns = 0
    value = job["request"]

    def fake_call(self, client, model, system, tools, messages):
        nonlocal turns
        turns += 1
        usage = SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30)
        if turns == 1:
            if value == "progress fixture":
                inputs = {"message": "Read three records; preparing result."}
                tc = ToolCall("call_progress", "send_message", inputs)
            else:
                inputs = {"path": "outputs/result.txt", "content": value}
                tc = ToolCall("call_write", "write_file", inputs)
            raw = SimpleNamespace(content="", tool_calls=[
                SimpleNamespace(id=tc.id, function=SimpleNamespace(
                    name=tc.name, arguments=json.dumps(inputs)))])
            return ParsedResponse("tool_use", "", None, [tc], usage, raw)
        result = next(m["content"] for m in reversed(messages)
                      if m.get("role") == "tool")
        # A real second model turn must receive its own tool result.
        included = any("add a provenance note" in str(m.get("content", "")) for m in messages
                       if m.get("role") == "user")
        extra = " | Steering received." if included else ""
        return ParsedResponse("end_turn", f"Tool result: {result}{extra}", None, [], usage)

    # Do not request real model results or load test data from a remote service.
    with patch.object(agent_module, "OpenAI", return_value=SimpleNamespace()), \
            patch.object(OpenAIAdapter, "call", fake_call), \
            patch("mcp_manager.load_mcp"), patch("hooks._cache", {}):
        run_job(config, job, workspace, pipe)


class ManagedWorkerTests(unittest.TestCase):
    def test_explicit_worker_progress_crosses_ipc_without_streaming(self):
        ctx = multiprocessing.get_context("spawn")
        config = {"provider": "openai", "model": "gpt-4o-mini", "openai_api_key": "offline-test-key",
                  "dream_enabled": False, "job_limits": {"max_model_calls": 4, "max_tool_calls": 4}}
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "job" / "workspace"
            (workspace / "outputs").mkdir(parents=True)
            (workspace / "inputs").mkdir()
            parent, child = ctx.Pipe()
            job = {"profile": None, "planning": False, "coordinator": False, "request": "progress fixture"}
            process = ctx.Process(target=fake_worker, args=(config, job, str(workspace), child))
            process.start()
            child.close()
            packets = []
            try:
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    if not parent.poll(0.25):
                        continue
                    packet = read_packet(parent)
                    packets.append(packet)
                    if packet["kind"] == "done":
                        break
                self.assertEqual([p for p in packets if p["kind"] == "milestone"],
                                 [{"kind": "milestone", "text": "Read three records; preparing result."}])
                self.assertEqual(packets[-1]["kind"], "done")
                self.assertEqual(packets[-1]["status"], "succeeded")
                self.assertFalse(any(p["kind"] == "approval" for p in packets))
                self.assertIn("delivery is not confirmed", packets[-1]["result"])
            finally:
                parent.close()
                process.join(3)
                if process.is_alive():
                    process.terminate()
                    process.join(3)

    def test_parallel_workers_independent_approval_and_artifact(self):
        context = multiprocessing.get_context("spawn")
        config = {
            "provider": "openai", "model": "gpt-4o-mini", "openai_api_key": "offline-test-key",
            "dream_enabled": False, "job_limits": {"max_model_calls": 4, "max_tool_calls": 4},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processes = []
            results = {}
            packets = {}
            try:
                for key in ("A", "B"):
                    workspace = root / key / "workspace"
                    (workspace / "outputs").mkdir(parents=True)
                    (workspace / "inputs").mkdir()
                    parent, child = context.Pipe()
                    job = {"profile": None, "planning": False, "coordinator": False,
                           "request": f"Only job {key} owns this artifact."}
                    process = context.Process(target=fake_worker, args=(config, job, str(workspace), child))
                    process.start()
                    child.close()
                    processes.append((key, process, parent))
                    packets[key] = []
                deadline = time.monotonic() + 25
                while len(results) != len(processes) and time.monotonic() < deadline:
                    for key, process, pipe in processes:
                        if key in results or not pipe.poll(0.05):
                            continue
                        try:
                            packet = read_packet(pipe)
                        except EOFError:
                            self.fail(f"Worker {key} exited before sending a terminal result")
                        packets[key].append(packet)
                        if packet["kind"] == "approval":
                            send_packet(pipe, "answer", nonce=packet["nonce"],
                                        decision="approved" if key == "A" else "denied")
                        elif packet["kind"] == "done":
                            results[key] = packet
                self.assertEqual(set(results), {"A", "B"}, results)
                for key in ("A", "B"):
                    self.assertEqual(results[key]["status"], "succeeded", results[key])
                    self.assertEqual(sum(p["kind"] == "approval" for p in packets[key]), 1)
                    history = json.loads((root / key / "state" / "conversation.json").read_text())
                    self.assertIn(f"Only job {key} owns this artifact.", json.dumps(history))
                    self.assertNotIn("offline-test-key", json.dumps(history))
                self.assertEqual((root / "A" / "workspace" / "outputs" / "result.txt").read_text(),
                                 "Only job A owns this artifact.")
                self.assertFalse((root / "B" / "workspace" / "outputs" / "result.txt").exists())
                self.assertIn("Denied", results["B"]["result"])
            finally:
                for _, process, pipe in processes:
                    pipe.close()
                    process.join(2)
                    if process.is_alive():
                        process.terminate()
                        process.join(2)


    def test_controller_real_workers_attachment_and_scoped_delivery(self):
        from artifacts import Attachment, read_output, save_input
        from jobs import JobStore
        from main import Controller
        from telegram import TelegramCallback, TelegramMessage

        class FakeTelegram:
            def __init__(self):
                self.messages = []
                self.approvals = []
                self.files = []

            def send(self, chat, text):
                self.messages.append((chat, text))
                return True

            send_chunked = send

            def send_inline_keyboard(self, chat, text, buttons):
                if buttons[0][1].startswith("yes:"):
                    self.approvals.append((chat, buttons))
                return True

            def answer_callback(self, query_id, text=""):
                return True

            def download_input(self, message, workspace):
                return save_input(workspace, message.attachment, [b"a,b\n1,2\n"])

            def send_output(self, chat, owner, workspace, name):
                if chat != owner:
                    raise AssertionError("cross-owner delivery")
                self.files.append((chat, name, read_output(workspace, name)))
                return True

        config = {
            "allow_from_chat_ids": [1001, 1002], "provider": "openai", "model": "gpt-4o-mini",
            "openai_api_key": "offline-test-key", "dream_enabled": False, "max_running_jobs": 2,
            "job_limits": {"max_model_calls": 4, "max_tool_calls": 4, "max_wall_seconds": 30},
        }
        with tempfile.TemporaryDirectory() as tmp:
            tg = FakeTelegram()
            store = JobStore(Path(tmp))
            controller = Controller(config, tg, store, target=fake_worker)
            try:
                attachment = Attachment(file_id="synthetic", name="data.csv", size=8, mime_type="text/csv")
                event = TelegramMessage(10, 1001, "Create report A", attachment)
                controller.handle(event)
                controller.handle(event)  # Duplicate Telegram update must not create a second job.
                controller.handle(TelegramMessage(11, 1002, "Create report B"))
                a, = store.recent(1001)
                b, = store.recent(1002)
                self.assertEqual((store.workspace(a["id"]) / "inputs" / "data.csv").read_bytes(), b"a,b\n1,2\n")
                deadline = time.monotonic() + 25
                handled = set()
                while time.monotonic() < deadline:
                    controller.tick()
                    for chat, buttons in tg.approvals:
                        action = buttons[0][1] if chat == 1001 else buttons[1][1]
                        if action in handled:
                            continue
                        handled.add(action)
                        # A second, separately authorized chat is not the owner of the first job.
                        if chat == 1001:
                            controller.handle(TelegramCallback(101, 1002, action, "wrong-owner"))
                            controller.handle(TelegramMessage(
                                102, 1001, f"/steer {a['id']} add a provenance note"))
                            controller.tick()  # Forward while the existing approval still waits.
                        controller.handle(TelegramCallback(200 + chat, chat, action, f"cb-{chat}"))
                    if not controller.workers:
                        break
                    time.sleep(0.02)
                a, b = store.get(1001, a["id"]), store.get(1002, b["id"])
                self.assertEqual((a["status"], b["status"]), ("succeeded", "succeeded"), (a["result"], b["result"]))
                self.assertEqual(json.loads(a["outputs"]), ["result.txt"])
                self.assertEqual(json.loads(b["outputs"]), [])
                self.assertIn("Steering received.", a["result"])
                self.assertNotIn("Steering received.", b["result"])
                notes = store.steering(1001, a["id"])
                self.assertEqual(len(notes), 1)
                self.assertEqual(notes[0]["status"], "at model checkpoint")
                self.assertEqual((a["in_tokens"], a["out_tokens"]), (40, 20))
                controller.handle(TelegramMessage(50, 1002, f"/file {a['id']} result.txt"))
                self.assertEqual(tg.files, [])
                controller.handle(TelegramMessage(51, 1001, f"/file {a['id']} result.txt"))
                self.assertEqual(len(tg.files), 1)
                self.assertEqual(tg.files[0][:2], (1001, "result.txt"))
                self.assertIn(b"Create report A", tg.files[0][2])
                self.assertNotIn(b"Create report B", tg.files[0][2])
            finally:
                controller.close()

if __name__ == "__main__":
    unittest.main()
