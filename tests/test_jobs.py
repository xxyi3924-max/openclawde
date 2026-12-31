"""Exercise real spawn + SQLite without Telegram, credentials, SDKs or external I/O."""
import json
import multiprocessing
import os
import tempfile
import time
import unittest
from pathlib import Path

from artifacts import Attachment, ArtifactError
from jobs import JobError, JobStore, redact
from job_worker import approval_preview, read_packet, send_packet, run_job
from main import Controller, RESUME_NOTE
from telegram import TelegramCallback, TelegramMessage


def fake_runner(config, job, workspace, pipe):
    if "telegram_token" in config:
        raise AssertionError("Bot credential passed to a worker")
    if job["prompt"] == "progress then wait":
        for text in ("", 42, "hidden\u202e text", "Found 4 rows: fake-model-secret", "Found 4 rows: fake-model-secret"):
            send_packet(pipe, "milestone", text=text)
        send_packet(pipe, "tool", name="data_read")
        read_packet(pipe)
        send_packet(pipe, "done", status="succeeded", result="Done.")
        send_packet(pipe, "milestone", text="Late packet.")
        return
    if job["prompt"] == "steer me":
        send_packet(pipe, "tool", name="ready_for_update")
        msg = read_packet(pipe)
        if msg["kind"] == "steer":
            send_packet(pipe, "steering", id=msg["id"])
            send_packet(pipe, "done", status="succeeded", result=msg["text"])
        return
    if job["prompt"] == "stuck":
        send_packet(pipe, "tool", name="waiting_for_io")
        time.sleep(60)  # synthetic unresponsive SDK; no network, tools or subprocesses
    if job["prompt"] == "crash":
        os._exit(7)
    if job["prompt"].startswith("hold"):
        nonce = "0" * 24  # deliberately identical across jobs: id + owner must still match
        send_packet(pipe, "approval", nonce=nonce, tool="write_file", detail='{"path":"x"}', risk="medium")
        msg = read_packet(pipe)
        if msg["kind"] != "answer" or msg["decision"] != "approved":
            send_packet(pipe, "done", status="interrupted", result="Denied / stopped")
            return
    (Path(workspace) / "outputs" / "note.txt").write_text("one owned result")
    send_packet(pipe, "tool", name="read_file")
    send_packet(pipe, "usage", input_tokens=10, output_tokens=7, total_tokens=17)
    send_packet(pipe, "done", status="succeeded", result=job["request"])


def orphan_worker(report, pipe, workspace):
    # A deterministic, offline double for an SDK call which ignores cancellation.
    from types import SimpleNamespace
    from unittest.mock import patch
    class StalledAgent:
        def __init__(self, config):
            pass
        def respond(self, _):
            report.send(os.getpid())
            (workspace / "ready").touch()
            time.sleep(60)

    modules = {"agent": SimpleNamespace(Agent=StalledAgent),
               "tools": SimpleNamespace(cancel=lambda: None, set_planning_mode=lambda _: None),
               "coordinator": SimpleNamespace(set_coordinator_mode=lambda _: None)}
    job = dict(profile=None, planning=False, coordinator=False, request="block")
    with patch.dict("sys.modules", modules):
        run_job({"job_stop_grace_seconds": .1}, job, workspace, pipe)


def aborting_controller(report, workspace):
    ctx = multiprocessing.get_context("spawn")
    held, child = ctx.Pipe()
    worker = ctx.Process(target=orphan_worker, args=(report, child, workspace))
    worker.start()
    child.close()
    # os._exit mimics losing the controller mid-call, including all of its file handles.
    until = time.monotonic() + 10
    while not (workspace / "ready").exists() and time.monotonic() < until:
        time.sleep(.01)
    os._exit(1)


class FakeTelegram:
    def __init__(self):
        self.messages = []
        self.keyboards = {}
        self.controls = []
        self.answers = []
        self.inputs = self.outputs = 0
        self.ids = {}
        self.network_ok = True
        self.should_fail_input = False

    def send(self, chat, text):
        self.messages.append((chat, text))
        return self.network_ok

    send_chunked = send

    def send_inline_keyboard(self, chat, text, buttons):
        if buttons[0][1].startswith("yes:"):
            self.approval_text = text
            self.keyboards[buttons[0][1].split(":")[1]] = (chat, buttons)
        else:
            self.messages.append((chat, text))
            self.controls.append((chat, buttons))
        if self.network_ok:
            self.ids[chat] = self.ids.get(chat, 0) + 1
            return self.ids[chat]
        return 0

    def answer_callback(self, query_id, text=""):
        self.answers.append((query_id, text))

    def download_input(self, event, workspace):
        self.inputs += 1
        if self.should_fail_input:
            raise ArtifactError("file unavailable")
        return "safe.csv"

    def send_output(self, owner, expected, workspace, filename):
        assert owner == expected and (workspace / "outputs" / filename).is_file()
        self.outputs += 1


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tg = FakeTelegram()
        self.cfg = {"allow_from_chat_ids": [41, 52], "max_running_jobs": 2,
                    "telegram_token": "fake-transport-secret", "openai_api_key": "fake-model-secret"}
        self.start()
        self.addCleanup(lambda: self.app.close())
        self.seq = 0

    def start(self):
        self.store = JobStore(self.tmp.name)
        self.app = Controller(self.cfg, self.tg, self.store, target=fake_runner)

    def msg(self, text, owner=41, attachment=None, reply_to=None):
        self.seq += 1
        event = TelegramMessage(self.seq, owner, text, attachment, reply_to)
        self.app.handle(event)
        return event

    def latest(self, owner=41):
        return self.store.recent(owner, 1)[0]

    def callback(self, owner, data):
        self.seq += 1
        self.app.handle(TelegramCallback(self.seq, owner, data, f"cb{self.seq}"))

    def tick_until(self, predicate):
        until = time.monotonic() + 12
        while time.monotonic() < until:
            self.app.tick()
            if predicate():
                return
            time.sleep(.01)
        self.fail("Timed out waiting for the fake runner")

    def test_queue_and_scoped_cancel_approval(self):
        self.msg("hold A")
        a = self.latest()["id"]
        self.msg("hold B", 52)
        b = self.latest(52)["id"]
        self.msg("later")
        c = self.latest()["id"]
        self.tick_until(lambda: len(self.tg.keyboards) == 2)
        self.assertEqual(self.store.get(41, c)["status"], "queued")
        yes_a = self.tg.keyboards[a][1][0][1]
        yes_b = self.tg.keyboards[b][1][0][1]
        self.callback(52, yes_a)
        self.callback(41, yes_b)
        self.msg("/stop " + b)  # not owned
        self.assertIn("No such job", self.tg.messages[-1][1])
        self.assertEqual(self.store.get(52, b)["status"], "running")
        self.msg("/stop " + a)
        self.callback(41, yes_a)  # late callback after user's stop
        self.callback(52, yes_b)
        self.callback(52, yes_b)  # already decided, no second approval
        self.tick_until(lambda: not self.app.workers and self.store.get(41, c)["status"] == "succeeded")
        self.assertEqual(self.store.get(41, a)["status"], "interrupted")
        self.assertEqual(self.store.get(52, b)["status"], "succeeded")

    def test_atomic_update_restart_and_redaction(self):
        event = self.msg("Analyze fake-model-secret using fake-transport-secret")
        job = self.latest()
        self.assertNotIn("secret", job["prompt"])
        self.app.handle(event)
        self.app.close()
        self.start()
        self.app.handle(event)
        self.assertEqual([r["id"] for r in self.store.recent(41)], [job["id"]])
        self.tick_until(lambda: not self.app.workers and self.latest()["status"] == "succeeded")
        self.assertEqual(self.latest()["in_tokens"], 10)
        self.assertEqual(self.latest()["out_tokens"], 7)
        self.assertEqual(self.latest()["notice"], "sent")
        self.assertNotIn("secret", self.latest()["result"])

    def test_recover_interrupted_without_replay_and_explicit_follow(self):
        self.msg("Old request: do not replay.")
        first = self.store.claim()
        self.app.close()
        self.start()
        self.app.tick()
        self.assertFalse(self.app.workers)
        self.assertEqual(self.latest()["status"], "interrupted")
        self.msg("/resume " + first["id"])
        resumed = self.latest()
        self.assertEqual(resumed["session"], first["session"])
        self.assertEqual(resumed["parent"], first["id"])
        self.assertEqual(resumed["planning"], 1)
        self.assertEqual(resumed["prompt"], RESUME_NOTE)
        self.assertNotEqual(resumed["id"], first["id"])
        self.msg("/follow " + first["id"] + " Report what we know.")
        self.assertEqual(self.latest()["prompt"], "Report what we know.")
        self.tick_until(lambda: not self.app.workers and self.latest()["status"] == "succeeded")
        self.assertIn("reference only", self.latest()["result"])

    def test_attachment_round_trip_owner_and_dedup(self):
        attachment = Attachment("fake-file", "safe.csv", 10, "text/csv")
        event = self.msg("Read this.", attachment=attachment)
        job_id = self.latest()["id"]
        self.app.handle(event)
        self.assertEqual(self.tg.inputs, 1)
        self.tick_until(lambda: self.latest()["status"] == "succeeded")
        self.assertEqual(json.loads(self.latest()["inputs"]), ["safe.csv"])
        self.assertEqual(json.loads(self.latest()["outputs"]), ["note.txt"])
        self.msg(f"/file {job_id} nonexistent.txt")
        self.msg(f"/file {job_id} note.txt", owner=52)
        self.assertEqual(self.tg.outputs, 0)
        sent = self.msg(f"/file {job_id} note.txt")
        self.app.handle(sent)
        self.assertEqual(self.tg.outputs, 1)

    def test_staging_failure_never_admitted(self):
        self.tg.should_fail_input = True
        event = self.msg("Check", attachment=Attachment("x", "x.csv", 1, "text/csv"))
        self.app.handle(event)
        self.app.tick()
        self.assertFalse(self.app.workers)
        self.assertEqual(self.tg.inputs, 1)
        self.assertEqual(self.latest()["status"], "failed")

    def test_worker_abrupt_exit_and_notice_uncertainty(self):
        self.tg.network_ok = False
        self.msg("crash")
        self.tick_until(lambda: not self.app.workers and self.latest()["status"] == "interrupted")
        count = len(self.tg.messages)
        self.assertEqual(self.latest()["notice"], "attempted")
        self.app.close()
        self.start()
        self.app.tick()
        self.assertEqual(len(self.tg.messages), count)
        self.msg("/job " + self.latest()["id"])
        self.assertIn("Nothing was replayed", self.tg.messages[-1][1])

    def test_revoking_owner_prevents_queued_work(self):
        self.msg("should not run", owner=52)
        self.app.close()
        self.cfg["allow_from_chat_ids"] = [41]
        self.start()
        self.app.tick()
        self.assertEqual(self.latest(52)["status"], "cancelled")
        self.assertFalse(self.app.workers)

    def test_commands_and_validation(self):
        self.msg("/plan")
        self.msg("/coord")
        self.msg("test fresh modes")
        self.assertEqual((self.latest()["planning"], self.latest()["coordinator"]), (1, 1))
        self.msg("/new --profile missing request")
        self.assertIn("Unknown model profile", self.tg.messages[-1][1])
        self.msg("", attachment=Attachment("x", "x.csv", 1, "text/csv"))
        self.assertIn("caption", self.tg.messages[-1][1])
        self.msg("/file")
        self.assertIn("Use /file", self.tg.messages[-1][1])
        self.msg("stranger", owner=99)
        self.assertFalse(self.store.recent(99))
        self.msg("/agents")
        self.assertIn("Agent types:", self.tg.messages[-1][1])

    def test_stop_unresponsive_worker_frees_slot_and_shutdown_reaps(self):
        self.app.capacity = 1
        self.app.grace = .1
        self.msg("stuck")
        stuck = self.latest()["id"]
        self.msg("next")
        self.tick_until(lambda: self.store.get(41, stuck)["progress"] == "Tool: waiting_for_io")
        self.msg("/stop " + stuck)
        self.tick_until(lambda: not self.app.workers and self.latest()["status"] == "succeeded")
        self.assertEqual(self.store.get(41, stuck)["status"], "interrupted")
        self.msg("stuck")
        self.tick_until(lambda: self.latest()["progress"] == "Tool: waiting_for_io")
        job_id = self.latest()["id"]
        self.app.close()
        self.assertFalse(self.app.workers)
        self.start()
        self.assertEqual(self.store.get(41, job_id)["status"], "interrupted")

    def test_deadline_limits_a_nonresponsive_worker(self):
        self.app.grace = .1
        self.msg("stuck")
        self.tick_until(lambda: self.latest()["progress"] == "Tool: waiting_for_io")
        self.app.workers[self.latest()["id"]].deadline = 0
        self.tick_until(lambda: not self.app.workers)
        self.assertEqual(self.latest()["status"], "limited")
        self.assertIn("Wall-time limit", self.latest()["result"])

    def test_total_only_usage_never_invents_breakdown(self):
        self.msg("check")
        job = self.store.claim()
        self.store.usage(job["id"], None, None, 16)
        self.msg("/tokens")
        self.assertIn("unknown input, unknown output, 16 total", self.tg.messages[-1][1])
        self.store.usage(job["id"], 4, 2, 6)
        self.msg("/tokens")
        self.assertIn("4 (partial) input, 2 (partial) output, 22 total", self.tg.messages[-1][1])

    def test_live_steering_only_goes_to_its_current_owner_and_job(self):
        self.msg("steer me")
        a = self.latest()["id"]
        self.msg("hold B", owner=52)
        b = self.latest(52)["id"]
        self.tick_until(lambda: self.store.get(41, a)["progress"] and b in self.tg.keyboards)
        self.msg(f"/steer {a} not from my owner", owner=52)
        event = self.msg(f"/steer {a} Only summarize the CSV.")
        self.app.handle(event)
        self.tick_until(lambda: self.store.get(41, a)["status"] == "succeeded")
        self.assertEqual(self.store.get(41, a)["result"], "Only summarize the CSV.")
        notes = self.store.steering(41, a)
        self.assertEqual([n["status"] for n in notes], ["at model checkpoint"])
        self.assertEqual(self.store.get(52, b)["status"], "running")
        self.assertFalse(self.store.steering(52, b))
        self.msg(f"/job {a}")
        self.assertIn("at model checkpoint", self.tg.messages[-1][1])
        self.assertNotIn("Last step: Waiting", self.tg.messages[-1][1])

    def test_restart_never_replays_unconfirmed_steering(self):
        self.msg("old")
        old = self.store.claim()
        self.msg("/steer " + old["id"] + " Forwarded, but no ack.")
        self.store.forward_steering(old["id"])
        self.msg("/steer " + old["id"] + " Queued before restart.")
        self.app.close()
        self.start()
        notes = self.store.steering(41, old["id"])
        self.assertEqual([n["status"] for n in notes], ["not sent", "unconfirmed"])
        self.assertFalse(self.store.forward_steering(old["id"]))

    def test_parent_death_reaps_stuck_orphan(self):
        workspace = Path(self.tmp.name) / "orphan" / "workspace"
        workspace.mkdir(parents=True)
        ctx = multiprocessing.get_context("spawn")
        report, writer = ctx.Pipe(duplex=False)
        controller = ctx.Process(target=aborting_controller, args=(writer, workspace))
        controller.start()
        writer.close()
        try:
            self.assertTrue(report.poll(10), "stalled worker did not start")
            pid = report.recv()
            self.assertIsInstance(pid, int)
            controller.join(5)
            self.assertEqual(controller.exitcode, 1)
            # The grandchild holds the last copy of this pipe; EOF proves it exited.
            self.assertTrue(report.poll(5), "worker survived its controller")
            with self.assertRaises(EOFError):
                report.recv()
        finally:
            if controller.is_alive():
                controller.terminate()
                controller.join()
            report.close()

    def test_nonsecret_overview_and_redaction(self):
        text = 'api_key="one test" password=password123 Bearer sample '
        text += 'https://user:pass@localhost ghp_' + 'x' * 24
        cleaned = redact(text, {})
        for private in ('one test', 'password123', 'sample', 'user:pass', 'ghp_'):
            self.assertNotIn(private, cleaned)
        self.assertEqual(redact("A note on dictionary keys", {}), "A note on dictionary keys")

    def test_approval_preview_preserves_unicode_but_escapes_invisible_controls(self):
        supplied = {"path": "报告.txt", "content": "visible\u202ehidden\u200b\ud800"}
        preview = approval_preview(supplied)
        self.assertIn("报告.txt", preview)
        self.assertIn(r"\u202e", preview)
        self.assertIn(r"\u200b", preview)
        self.assertIn(r"\ud800", preview)
        self.assertEqual(json.loads(preview), supplied)

    def test_mobile_controls_prefix_and_owner_bound_files(self):
        self.msg("First older job")
        a = self.latest()["id"]
        self.msg("Other owner's job", owner=52)
        b = self.latest(52)["id"]
        self.assertEqual(self.tg.controls[0][1], [("View job", f"job:{a}")])
        self.callback(52, f"job:{a}")
        self.assertIn("No such job", self.tg.answers[-1][1])
        self.msg("/job " + a[:8])
        self.assertIn(a, self.tg.messages[-1][1])
        self.tick_until(lambda: not self.app.workers and self.store.get(41, a)["status"] == "succeeded")
        self.assertIn((41, [("Get note.txt", f"file:{a}:0")]), self.tg.controls)
        self.callback(41, f"files:{a}")
        self.assertEqual(self.tg.controls[-1][1], [("1. note.txt", f"file:{a}:0")])
        self.callback(52, f"file:{a}:0")
        self.callback(41, f"file:{a}:99")
        self.assertEqual(self.tg.outputs, 0)
        self.callback(41, f"file:{a}:0")
        self.assertEqual(self.tg.outputs, 1)
        self.msg("/job " + b[:8])
        self.assertIn("No such job", self.tg.messages[-1][1])

    def test_bounded_plain_title_on_approval_and_state_buttons(self):
        from main import job_title
        prompt = "hold review\u202e report" + "🙂" * 100
        title = job_title(prompt)
        self.assertNotIn("\u202e", title)
        self.assertLessEqual(len(title), 80)
        self.assertTrue(title.endswith("…"))
        self.msg(prompt)
        job = self.latest()["id"]
        self.tick_until(lambda: job in self.tg.keyboards)
        self.assertIn(title, self.tg.approval_text)
        self.assertIn('{"path":"x"}', self.tg.approval_text)
        self.assertNotIn("\u202e", self.tg.approval_text)
        self.callback(41, self.tg.keyboards[job][1][1][1])
        self.tick_until(lambda: self.latest()["status"] == "interrupted")
        self.assertIn((41, [("All jobs", "jobs")]), self.tg.controls)
        self.callback(41, "jobs")
        self.assertIn(title, self.tg.messages[-1][1])

    def test_unverified_bot_does_not_create_or_recover_job_store(self):
        from unittest.mock import Mock, patch
        import main
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            state = Path(tmp) / "jobs"
            config.write_text(json.dumps({"telegram_token": "123:fixture", "allow_from_chat_ids": [41],
                                          "job_state_dir": str(state)}))
            with patch.object(main, "CONFIG_FILE", config), \
                    patch.object(main, "TelegramHandler", return_value=Mock(bot_id=None)):
                with self.assertRaisesRegex(SystemExit, "no jobs were started"):
                    main.main()
            self.assertFalse(state.exists())

    def test_state_is_bound_to_bot_identity_and_not_its_rotatable_secret(self):
        self.app.close()
        self.tg.bot_id = "947"
        self.start()
        self.msg("a durable job")
        card = self.tg.ids[41]
        original = self.latest()["id"]
        self.app.close()
        self.tg.bot_id = "948"
        other_store = JobStore(self.tmp.name)
        try:
            with self.assertRaisesRegex(JobError, "another Telegram bot"):
                Controller(self.cfg, self.tg, other_store, target=fake_runner)
        finally:
            other_store.db.close()
        self.tg.bot_id = "947"
        self.start()
        self.assertEqual(self.store.replied_job(41, card)["id"], original)

    def test_first_run_config_errors_are_actionable_and_do_not_echo_json(self):
        from unittest.mock import patch
        from main import main
        config = Path(self.tmp.name) / "config.json"
        with patch("main.CONFIG_FILE", config), patch("main.TelegramHandler") as transport:
            with self.assertRaisesRegex(SystemExit, "Copy config.example"):
                main()
            config.write_text('{"telegram_token": "not-for-output",')
            with self.assertRaisesRegex(SystemExit, "JSON syntax") as error:
                main()
            self.assertNotIn("not-for-output", str(error.exception))
            transport.assert_not_called()

    def test_staging_hint_only_for_large_or_unknown_input(self):
        from unittest.mock import patch
        for size in (0, 2 * 1024 * 1024, None):
            with self.subTest(size=size):
                self.tg.messages.clear()
                def capture(event, workspace):
                    self.assertEqual(self.latest()["status"], "staging")
                    self.assertEqual(any(t.startswith("Receiving safe.csv") for _, t in self.tg.messages), bool(size) or size is None)
                    return "safe.csv"
                with patch.object(self.tg, "download_input", side_effect=capture):
                    self.msg("Read file", attachment=Attachment("id", "safe.csv", size, "text/csv"))
                self.assertEqual(self.latest()["status"], "queued")

    def test_example_placeholder_refused_before_transport_startup(self):
        from unittest.mock import patch
        from main import main
        config = Path(self.tmp.name) / "config.json"
        config.write_text(json.dumps({**self.cfg, "telegram_token": "YOUR_TELEGRAM_BOT_TOKEN"}))
        with patch("main.CONFIG_FILE", config), patch("main.TelegramHandler") as transport:
            with self.assertRaisesRegex(SystemExit, "BotFather"):
                main()
            transport.assert_not_called()

    def test_reply_steers_then_follows_across_restart(self):
        self.msg("steer me")
        original = self.latest()["id"]
        card = self.tg.ids[41]
        self.msg("not yet", reply_to=card)
        self.assertIn("queued", self.tg.messages[-1][1])
        self.assertFalse(self.store.steering(41, original))
        self.tick_until(lambda: self.latest()["progress"] == "Tool: ready_for_update")
        doc = Attachment("abc", "safe.csv", 4, "text/csv")
        self.msg("add this", attachment=doc, reply_to=card)
        self.assertIn("only accepts text", self.tg.messages[-1][1])
        self.assertEqual(self.tg.inputs, 0)
        steer = self.msg("Group by month.", reply_to=card)
        self.app.handle(steer)
        self.tick_until(lambda: self.latest()["status"] == "succeeded")
        self.assertEqual(self.latest()["result"], "Group by month.")
        self.assertEqual(len(self.store.steering(41, original)), 1)
        self.assertIn("Reply here", self.tg.messages[-1][1])
        result_card = self.tg.ids[41]
        self.app.close()
        self.start()
        follow = self.msg("Compare it to this file.", attachment=doc, reply_to=result_card)
        self.app.handle(follow)
        child = self.latest()
        self.assertEqual(child["parent"], original)
        self.assertEqual(child["prompt"], "Compare it to this file.")
        self.assertEqual(self.tg.inputs, 1)
        self.assertIn("Queued follow-up", self.tg.messages[-1][1])
        self.assertEqual(len(self.store.recent(41)), 2)
        self.msg("Separate task.")
        self.assertIsNone(self.latest()["parent"])

    def test_reply_rejects_unknown_targets_and_respects_explicit_commands(self):
        self.msg("task A")
        card_a = self.tg.ids[41]
        a = self.latest()["id"]
        self.msg("a reply cannot cross owners", owner=52, reply_to=card_a)
        self.assertFalse(self.store.recent(52))
        self.assertIn("/new", self.tg.messages[-1][1])
        self.msg("/new task B", owner=52, reply_to=card_a)
        self.assertEqual(self.tg.ids[52], card_a)
        self.assertEqual(self.store.replied_job(52, card_a)["id"], self.latest(52)["id"])
        self.assertEqual(self.store.replied_job(41, card_a)["id"], a)
        self.msg("/start", reply_to=card_a)
        self.assertIn("Reply to a job card", self.tg.messages[-1][1])
        self.msg("/new another task", reply_to=card_a)
        self.assertIsNone(self.latest()["parent"])
        self.msg("/job " + a, reply_to=9876)
        self.assertEqual(self.store.replied_job(41, self.tg.ids[41])["id"], a)
        for target in (True, -1, 0, "1", 2**100, 9876):
            self.msg("not an independent task", reply_to=target)
            self.assertIn("/new", self.tg.messages[-1][1])
        self.assertEqual(len(self.store.recent(41)), 2)
        for receipt in (True, False, 0, -1, "4"):
            self.store.remember_card(52, receipt, a)
        self.assertEqual(self.store.replied_job(52, card_a)["id"], self.latest(52)["id"])

    def test_plain_stop_targets_only_the_known_replied_job(self):
        self.msg("hold first")
        a = self.latest()["id"]
        card_a = self.tg.ids[41]
        self.msg("hold second")
        b = self.latest()["id"]
        card_b = self.tg.ids[41]
        self.msg("stop", reply_to=9999)
        self.assertEqual(self.store.get(41, a)["status"], "queued")
        self.msg("STOP", reply_to=card_b)
        self.assertEqual(self.store.get(41, b)["status"], "cancelled")
        self.tick_until(lambda: a in self.tg.keyboards)
        self.msg("clear history", reply_to=card_a)
        self.assertFalse(self.store.steering(41, a))
        self.msg("stop", reply_to=card_a)
        self.assertTrue(self.app.workers[a].stopping)
        self.assertFalse(self.store.steering(41, a))

    def test_aggregate_job_list_opens_cards_without_guessing_a_reply_target(self):
        self.msg("/jobs")
        self.assertIn("Send a task", self.tg.messages[-1][1])
        self.msg("first task")
        first = self.latest()["id"]
        self.msg("second task")
        self.msg("/jobs")
        list_card = self.tg.ids[41]
        self.assertEqual(self.tg.controls[-1][1][0][1], "job:" + first)
        self.msg("bad target", reply_to=list_card)
        self.assertIn("/new", self.tg.messages[-1][1])
        self.callback(41, "job:" + first)
        self.assertEqual(self.store.replied_job(41, self.tg.ids[41])["id"], first)

    def test_reply_unknown_after_unconfirmed_card_and_during_stop(self):
        self.tg.network_ok = False
        self.msg("stuck")
        a = self.latest()["id"]
        self.msg("do not run", reply_to=1)
        self.assertIn("/new", self.tg.messages[-1][1])
        self.tg.network_ok = True
        self.tick_until(lambda: self.latest()["progress"] == "Tool: waiting_for_io")
        self.msg("/job " + a[:8])
        card = self.tg.ids[41]
        self.msg("/stop " + a)
        self.msg("wait no", reply_to=card)
        self.assertIn("stopping", self.tg.messages[-1][1])
        self.assertEqual(len(self.store.recent(41)), 1)

    def test_long_status_pages_are_replyable_and_do_not_add_empty_controls(self):
        self.msg("long report")
        row = self.store.claim()
        self.store.finish(row["id"], "succeeded", "🤖" * 5000)
        before = self.tg.ids[41]
        self.app.tick()
        pages = self.tg.messages[1:]
        self.assertEqual(len(pages), 3)
        for i, (_, page) in enumerate(pages, 1):
            self.assertLessEqual(len(page.encode("utf-16-le")) // 2, 4096)
            self.assertIn("🤖", page)
            self.assertEqual(self.store.replied_job(41, before + i)["id"], row["id"])
        self.assertIn("Reply here", pages[-1][1])

    def test_named_milestone_is_owner_scoped_deduplicated_and_not_a_tool_trace(self):
        self.msg("progress then wait")
        a = self.latest()["id"]
        self.tick_until(lambda: self.latest()["progress"] == "Tool: data_read")
        self.assertEqual(self.store.last_milestone(a), "Found 4 rows: [redacted]")
        updates = [(owner, text) for owner, text in self.tg.messages if text.startswith("Update ·")]
        self.assertEqual(len(updates), 1)
        self.assertEqual(updates[0][0], 41)
        self.assertIn("Update · progress then wait", updates[0][1])
        self.assertNotIn("fake-model-secret", updates[0][1])
        self.assertEqual(self.store.replied_job(41, self.tg.ids[41])["id"], a)
        self.msg("/job " + a)
        self.assertIn("Latest update: Found 4 rows", self.tg.messages[-1][1])
        self.assertIn("Last step: Tool: data_read", self.tg.messages[-1][1])
        self.msg("thanks", reply_to=self.tg.ids[41])
        self.tick_until(lambda: self.latest()["status"] == "succeeded")
        self.assertEqual(self.store.last_milestone(a), "Found 4 rows: [redacted]")
        self.assertEqual(sum(t.startswith("Update ·") for _, t in self.tg.messages), 1)

    def test_prefix_ambiguity_never_stops_wrong_job(self):
        from unittest.mock import patch
        with patch("jobs.secrets.token_hex", side_effect=["12345678aaaa0001", "12345678bbbb0002"]):
            self.msg("first")
            self.msg("second")
        first, second = "12345678aaaa0001", "12345678bbbb0002"
        self.msg("/stop 12345678")
        self.assertIn("More than one job", self.tg.messages[-1][1])
        self.assertEqual(self.store.get(41, first)["status"], "queued")
        self.assertEqual(self.store.get(41, second)["status"], "queued")
        self.msg("/stop 12345678aaaa")
        self.assertEqual(self.store.get(41, first)["status"], "cancelled")
        self.assertEqual(self.store.get(41, second)["status"], "queued")

    def test_overview_keeps_older_active_job_visible(self):
        self.msg("an older active job")
        old = self.latest()["id"]
        for i in range(15):
            self.msg(f"newer job {i}")
            self.msg("/stop " + self.latest()["id"])
        self.msg("/jobs")
        overview = self.tg.messages[-1][1]
        self.assertIn("Active (1)", overview)
        self.assertIn(old, overview.split("Recently finished")[0])
        self.assertNotIn("newer job 0", overview)

    def test_followup_accepts_attachment_and_profiles_are_discoverable(self):
        self.cfg["model_profiles"] = {"bounded": {"model": "gpt-4o-mini"}}
        self.msg("/profiles")
        self.assertIn("bounded", self.tg.messages[-1][1])
        self.msg("/settings")
        self.assertIn("execution", self.tg.messages[-1][1])
        self.msg("/new --profile bounded Old task")
        first = self.latest()["id"]
        self.tick_until(lambda: not self.app.workers and self.latest()["status"] == "succeeded")
        self.msg(f"/follow {first[:8]} Use this new file", attachment=Attachment("x", "safe.csv", 10, "text/csv"))
        row = self.latest()
        self.assertEqual(row["parent"], first)
        self.assertEqual(row["profile"], "bounded")
        self.assertEqual(json.loads(row["inputs"]), ["safe.csv"])

    def test_stop_is_signalled_before_telegram_ack(self):
        from unittest.mock import patch
        self.msg("stuck")
        self.tick_until(lambda: self.latest()["progress"] == "Tool: waiting_for_io")
        job_id = self.latest()["id"]
        self.app.grace = .05
        def ack(owner, message):
            self.assertTrue(self.app.workers[job_id].stopping)
            self.assertIsNotNone(self.app.workers[job_id].stop_since)
            self.assertEqual(self.app.workers[job_id].pending, {})
            return True
        with patch.object(self.tg, "send", side_effect=ack):
            self.msg("/stop " + job_id)
        self.tick_until(lambda: not self.app.workers)

    def test_single_controller_lock_and_transaction_rollback(self):
        other = JobStore(self.tmp.name)
        self.addCleanup(other.db.close)
        with self.assertRaises(JobError):
            Controller(self.cfg, self.tg, other, target=fake_runner)
        with self.assertRaises(RuntimeError):
            with self.store.update(60):
                self.store.create(41, "never committed")
                raise RuntimeError
        with self.store.update(60) as fresh:
            self.assertTrue(fresh)
        self.assertEqual(self.store.recent(41), [])


if __name__ == "__main__":
    unittest.main()
