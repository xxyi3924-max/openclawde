"""The runtime chooses paths at import time, exactly as it does in a spawned job."""
import functools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def in_worker(test):
    @functools.wraps(test)
    def run(self):
        if os.environ.get("OPENCLAWDE_TEST_CASE") == test.__name__:
            with patch("agent.OpenAI"), patch("mcp_manager.load_mcp"), patch("hooks._cache", {}):
                return test(self)
        with tempfile.TemporaryDirectory() as directory:
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join(map(str, (ROOT, ROOT / "tests"))),
                "OPENCLAWDE_TEST_CASE": test.__name__,
                "OPENCLAWDE_STATE_DIR": str(Path(directory) / "state"),
                "OPENCLAWDE_WORKSPACE": str(Path(directory) / "workspace"),
            }
            child = subprocess.run(
                [sys.executable, "-m", "unittest", "-q", f"test_runtime.RuntimeTests.{test.__name__}"],
                env=env, cwd=directory, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
    return run


class RuntimeTests(unittest.TestCase):
    def agent(self, **config):
        from agent import Agent
        return Agent({"provider": "openai", "model": "fixture", **config})

    @in_worker
    def test_public_progress_is_explicit_and_not_provider_stream(self):
        from agent import Agent
        from provider_adapters import OpenAIAdapter, ParsedResponse, ToolCall
        from types import SimpleNamespace
        import json
        owner = self.agent()
        progress = Mock(return_value="Progress queued (not delivery confirmation).")
        owner._progress_update = progress
        self.assertIn("send_message", {t["name"] for t in owner._get_tool_defs()})
        self.assertIsNone(owner.send_update)
        child = owner._new_child("fixture")
        self.assertNotIn("send_message", {t["name"] for t in child._get_tool_defs()})
        seen = []
        args = {"message": "Read three samples; computing the summary."}
        raw = SimpleNamespace(content="", tool_calls=[SimpleNamespace(
            id="t", function=SimpleNamespace(name="send_message", arguments=json.dumps(args)))])
        def reply(adapter, client, model, system, tools, messages):
            self.assertIsNone(adapter.send_update)
            seen.append(messages[:])
            if len(seen) == 1:
                return ParsedResponse("tool_use", "draft never sent", "private trace",
                                      [ToolCall("t", "send_message", args)], None, raw)
            return ParsedResponse("end_turn", "Done", "another private trace", [], None)
        with patch.object(OpenAIAdapter, "call", reply):
            self.assertEqual(owner.respond("Summarize the data"), "Done")
        progress.assert_called_once_with(args["message"])
        self.assertIn("not delivery confirmation", seen[1][-1]["content"])

    @in_worker
    def test_shared_task_store_separate_conversations(self):
        parent = self.agent()
        a = parent._new_child("alpha")
        b = parent._new_child("beta")
        self.assertIs(a.task_store, parent.task_store)
        self.assertIs(a.budget, b.budget)
        self.assertEqual(len({x.history.path for x in (parent, a, b)}), 3)
        self.assertEqual(parent.history.path, Path(os.environ["OPENCLAWDE_STATE_DIR"]) / "conversation.json")
        parent.history.append({"role": "user", "content": "parent"})
        parent.history.save()
        a.history.append({"role": "user", "content": "worker"})
        a.history.save()
        a.clear_history()
        self.assertEqual(a.history.history, [])
        self.assertEqual(self.agent().history.history, [{"role": "user", "content": "parent"}])

    @in_worker
    def test_only_owner_can_approve_and_cancellation_is_sticky(self):
        import tools
        from hooks import HookResult
        from runtime_paths import WORKSPACE
        parent = self.agent(autonomous=True, auto_approve_level="HIGH")
        child = parent._new_child("worker")
        veto = HookResult(decision="deny")
        veto._apply({"decision": "approve"})
        self.assertEqual(veto.decision, "deny")
        write = {"path": "owner-approved.txt", "content": "ok"}
        with patch("hooks.fire", return_value=HookResult(decision="approve")):
            direct = tools.execute("write_file", write)
            self.assertIn("Denied", direct)
            denied = child._execute_tool("write_file", write, child._make_permission_fn(0))
            self.assertIn("Denied", denied)
            self.assertFalse((WORKSPACE / write["path"]).exists())
            parent._permission_handler = Mock(return_value="approved")
            child._execute_tool("write_file", write, child._make_permission_fn(0))
            parent._permission_handler.assert_called_once_with("write_file", write, tools.RiskTier.MEDIUM)
            self.assertEqual((WORKSPACE / write["path"]).read_text(), "ok")

            def stop(*_):
                tools.cancel()
                tools.reset_cancel()
                return "approved"
            parent._permission_handler = stop
            interrupted = child._execute_tool("write_file", dict(write, path="late"), child._make_permission_fn(0))
            self.assertIn("Interrupted", interrupted)
            self.assertFalse((WORKSPACE / "late").exists())
            self.assertTrue(tools.is_cancelled())

    @in_worker
    def test_read_only_plan_and_capabilities_are_enforced_at_dispatch(self):
        import tools
        parent = self.agent()
        allow = Mock(return_value="approved")
        offered = {tool["name"] for tool in parent._get_tool_defs()}
        for name in ("queue_self_task", "set_goal", "send_message"):
            self.assertNotIn(name, offered)
            self.assertIn("Blocked", tools.execute(name, {}, permission_fn=allow))
        tools.set_planning_mode(True)
        self.assertIn("Blocked", tools.execute("exit_plan_mode", {"plan": "go"}, permission_fn=allow))
        self.assertIn("Blocked", parent._execute_tool("exit_plan_mode", {"plan": "go"}, allow))
        self.assertTrue(tools._planning_mode)
        self.assertIn("Blocked", self.agent(capabilities={"tools": False})._execute_tool("list_files", {}, allow))
        self.assertIn("Unknown", tools.execute("mcp__unknown", {}, permission_fn=allow))
        allow.assert_not_called()

    @in_worker
    def test_real_loop_checkpoint_is_only_visible_text(self):
        from provider_adapters import OpenAIAdapter, ParsedResponse
        from runtime_paths import STATE_DIR
        secret = "fixture-token-do-not-log"
        parent = self.agent(openai_api_key=secret)
        events = []
        parent._event_handler = lambda kind, payload: events.append((kind, payload))
        reply = ParsedResponse("end_turn", f"Done {secret} [[CONTINUE]]", "private scratch", [],
                               {"prompt_tokens": 12, "completion_tokens": 3})
        with patch.object(OpenAIAdapter, "call", return_value=reply):
            parent.respond("Please check " + secret)
        import tools
        self.assertEqual(parent.last_exit_reason, "end_turn")
        self.assertIsNotNone(tools.get_continuation())
        self.assertEqual(events, [("usage", {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15})])
        self.assertEqual([m["role"] for m in parent.history.history], ["user", "assistant"])
        for path in STATE_DIR.rglob("*"):
            if path.suffix in (".log", ".jsonl", ".json"):
                for value in ("private scratch", secret, "[[CONTINUE]]"):
                    self.assertNotIn(value, path.read_text())

    @in_worker
    def test_child_uses_same_budget_and_cannot_queue_parent_continuation(self):
        import tools
        from model_profiles import BudgetExceeded
        from provider_adapters import OpenAIAdapter, ParsedResponse
        parent = self.agent(job_limits={"max_model_calls": 1})
        child = parent._new_child("worker")
        reply = ParsedResponse("end_turn", "done [[CONTINUE]]", None, [], None)
        with patch.object(OpenAIAdapter, "call", return_value=reply) as send:
            self.assertEqual(child.respond("child task"), "done")
            self.assertIsNone(tools.get_continuation())
            with self.assertRaises(BudgetExceeded):
                parent.respond("parent task")
            send.assert_called_once()
        self.assertIn("Blocked", child._execute_tool("run_agent", {}, None))
        self.assertIn("Blocked", child._execute_tool("invoke_skill", {}, None))

    @in_worker
    def test_background_worker_is_joined_and_noncompletion_is_observable(self):
        import tools
        from agent import Agent
        parent = self.agent()
        def fail(worker, _):
            worker.last_exit_reason = "stuck"
            return "not finished"
        with patch.object(Agent, "respond", fail):
            tools.agent_tool.run_agent("fixture", "fake task", background=True)
            self.assertFalse(tools.agent_tool.wait_for_background())
        self.assertEqual(parent.task_store.list_all()[0]["status"], "failed")

    @in_worker
    def test_background_admission_is_bounded_without_blocking(self):
        import threading
        import tools
        from agent import Agent
        self.agent()
        release = threading.Event()
        def wait(worker, _):
            if not release.wait(5):
                raise TimeoutError("test worker not released")
            worker.last_exit_reason = "end_turn"
            return "finished"
        with patch.object(Agent, "respond", wait):
            try:
                for _ in range(4):
                    self.assertIn("launched", tools.agent_tool.run_agent("fixture", "wait", background=True))
                self.assertIn("Busy", tools.agent_tool.run_agent("fixture", "wait", background=True))
            finally:
                release.set()
            self.assertTrue(tools.agent_tool.wait_for_background())
            self.assertIn("launched", tools.agent_tool.run_agent("fixture", "next", background=True))
            self.assertTrue(tools.agent_tool.wait_for_background())

    @in_worker
    def test_failed_summary_preserves_original_messages(self):
        parent = self.agent()
        for text in ("first", "second", "third"):
            parent.history.append({"role": "user", "content": text})
        parent.history.save()
        before = parent.history.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "Empty summary"):
            parent.history.compact(lambda messages: "", keep_recent=1)
        parent.client.chat.completions.create.side_effect = RuntimeError("fixture")
        with self.assertRaisesRegex(RuntimeError, "original history retained"):
            parent.history.compact(parent._summarize_history, keep_recent=1)
        self.assertEqual(parent.history.path.read_bytes(), before)
        self.assertEqual(len(parent.history), 3)

    @in_worker
    def test_incomplete_provider_output_is_not_executed(self):
        from provider_adapters import OpenAIAdapter, ParsedResponse
        owner = self.agent(use_responses_api=True)
        output = [SimpleNamespace(type="message", content=[SimpleNamespace(text="partial")]),
                  SimpleNamespace(type="function_call", name="write_file", arguments="{}", call_id="1")]
        with patch.object(owner, "_execute_tool") as run:
            for status, reason, expected in (("failed", None, "error"),
                                             ("incomplete", "content_filter", "error"),
                                             ("incomplete", "max_output_tokens", "limited")):
                owner.client.responses.create.return_value = SimpleNamespace(
                    status=status, incomplete_details=SimpleNamespace(reason=reason), output=output)
                result = owner.respond("fixture")
                self.assertEqual(owner.last_exit_reason, expected)
                self.assertEqual("partial" in result, expected == "limited")
            run.assert_not_called()
        owner = self.agent()
        with patch.object(owner, "_execute_tool") as run:
            for reason in ("limited", "error"):
                result = ParsedResponse(reason, "partial", None, [], None)
                with patch.object(OpenAIAdapter, "call", return_value=result):
                    text = owner.respond("fixture")
                self.assertEqual(owner.last_exit_reason, reason)
                self.assertEqual("partial" in text, reason == "limited")
            run.assert_not_called()

    @in_worker
    def test_steering_follows_matched_tool_results_and_never_reaches_children(self):
        from agent import Agent
        from provider_adapters import AnthropicAdapter, OpenAIAdapter, ParsedResponse, ToolCall
        from copy import deepcopy
        instruction = {"role": "user", "content": "focus on the note"}
        for backend in ("openai", "anthropic", "responses"):
            with self.subTest(backend=backend), patch("agent.Anthropic"):
                owner = Agent({"provider": "anthropic" if backend == "anthropic" else "openai",
                               "model": "fixture", "use_responses_api": backend == "responses"})
                owner._take_steering = Mock(side_effect=[[], [("direction-1", instruction["content"])]])
                events = []
                owner._event_handler = lambda kind, data: events.append((kind, data.copy()))
                seen = []
                def complete(messages):
                    seen.append(deepcopy(messages))
                    first = len(seen) == 1
                    if backend == "responses":
                        output = ([SimpleNamespace(type="function_call", call_id="t", name="list_files",
                                                   arguments="{}")] if first else [])
                        return SimpleNamespace(status="completed", output=output)
                    if not first:
                        return ParsedResponse("end_turn", "done", None, [], None)
                    raw = SimpleNamespace(
                        tool_calls=[SimpleNamespace(id="t", function=SimpleNamespace(name="list_files", arguments="{}"))],
                        content=[SimpleNamespace(type="tool_use", id="t", name="list_files", input={})])
                    return ParsedResponse("tool_use", "", None, [ToolCall("t", "list_files", {})], None, raw)
                if backend == "responses":
                    owner.client.responses.create.side_effect = lambda **kw: complete(kw["input"])
                    owner.respond("test")
                else:
                    adapter = AnthropicAdapter if backend == "anthropic" else OpenAIAdapter
                    with patch.object(adapter, "call", side_effect=lambda *args: complete(args[-1])):
                        owner.respond("test")
                self.assertEqual(owner.last_exit_reason, "end_turn")
                self.assertEqual(seen[1][-1], instruction)
                self.assertNotIn(instruction, seen[0])
                previous = seen[1][-2]
                if backend == "anthropic":
                    self.assertEqual(previous["content"][0]["tool_use_id"], "t")
                elif backend == "openai":
                    self.assertEqual(previous["tool_call_id"], "t")
                else:
                    self.assertEqual(previous["call_id"], "t")
                self.assertEqual([data for kind, data in events if kind == "steering"], [{"id": "direction-1"}])
                self.assertIsNone(owner._new_child("fixture")._take_steering)

    @in_worker
    def test_coordinator_has_only_coordination_tools_and_fork_is_a_worker(self):
        import coordinator
        import tools
        from hooks import HookResult
        from agent import Agent
        coordinator.set_coordinator_mode(True)
        owner = self.agent()
        names = {t["name"] for t in owner._get_tool_defs()}
        self.assertIn("run_agent", names)
        self.assertIn("get_agent_output", names)
        self.assertNotIn("write_file", names)
        self.assertNotIn("run_shell", names)
        self.assertIn("Blocked", owner._execute_tool("run_shell", {"command": "echo test"}, None))
        def fake_child(worker, prompt):
            self.assertNotIn("You are the coordinator", worker._build_system_text())
            self.assertEqual({t["name"] for t in worker._get_tool_defs()},
                             {"run_shell", "read_file", "grep_files"})
            worker.last_exit_reason = "end_turn"
            return "reviewed"
        with patch.object(Agent, "respond", fake_child):
            self.assertIn("reviewed", tools.skill_tool.invoke_skill("review", "a file"))
        tools.set_planning_mode(True)
        self.assertNotIn("You are the coordinator", owner._build_system_text())
        self.assertNotIn("run_agent", {t["name"] for t in owner._get_tool_defs()})

    @in_worker
    def test_responses_worker_receives_updates_and_records_usage(self):
        from copy import deepcopy
        from tools import agent_registry
        owner = self.agent(use_responses_api=True)
        worker = owner._new_child("fixture")
        entry = agent_registry.register("fixture", None, "fixture")
        seen = []
        usage = SimpleNamespace(input_tokens=5, output_tokens=2, total_tokens=7)
        def fake(**kwargs):
            seen.append(deepcopy(kwargs["input"]))
            if len(seen) == 1:
                self.assertTrue(agent_registry.send_message("fixture", "focus on notes"))
                output = [SimpleNamespace(type="function_call", name="list_files", arguments="{}", call_id="t")]
            else:
                output = [SimpleNamespace(type="message", content=[SimpleNamespace(text="done")])]
            return SimpleNamespace(status="completed", output=output, usage=usage)
        worker.client.responses.create.side_effect = fake
        self.assertEqual(worker.respond("fixture"), "done")
        self.assertEqual(seen[1][-1], {"role": "user", "content": "[Message from coordinator]: focus on notes"})
        self.assertEqual(seen[1][-2]["call_id"], "t")
        self.assertEqual(entry.progress.tool_use_count, 1)
        self.assertEqual(entry.progress.input_tokens, 5)
        self.assertEqual(entry.progress.output_tokens, 4)
        self.assertEqual(owner.budget.snapshot()["reported_tokens"], 14)

    @in_worker
    def test_approval_rejection_explains_policy_without_execution(self):
        import tools
        from runtime_paths import WORKSPACE
        owner = self.agent()
        inputs = {"path": "not-written.txt", "content": "x"}
        for decision, text in (("too_large", "complete approval preview"), ("redacted", "sensitive data"),
                               ("expired", "expired"), ("unavailable", "delivered")):
            result = owner._execute_tool("write_file", inputs, lambda *_: decision)
            self.assertIn(text, result)
            self.assertFalse((WORKSPACE / inputs["path"]).exists())

    @in_worker
    def test_midrun_rate_limit_never_replays_tools_or_steering(self):
        import agent as runtime
        from provider_adapters import OpenAIAdapter, ParsedResponse, ToolCall
        from unittest.mock import patch
        class FakeRateLimit(Exception):
            pass
        for checkpoint in ("tool", "steer", "none"):
            owner = self.agent(fallback_model="fallback")
            calls = []
            if checkpoint == "steer":
                owner._take_steering = Mock(return_value=[(1, "new scope")])
            tc = ToolCall("id", "list_files", {})
            raw = SimpleNamespace(content="", tool_calls=[SimpleNamespace(id="id",
                    function=SimpleNamespace(name="list_files", arguments="{}"))])
            def fake(adapter, client, model, system, tools, messages):
                calls.append(model)
                if checkpoint == "tool" and len(calls) == 1:
                    return ParsedResponse("tool_use", "", None, [tc], None, raw)
                if model == "fixture":
                    raise FakeRateLimit()
                return ParsedResponse("end_turn", "fallback done", None, [], None)
            with patch.object(runtime, "OpenAIRateLimitError", FakeRateLimit), \
                    patch.object(OpenAIAdapter, "call", fake):
                result = owner.respond("fixture")
            if checkpoint == "none":
                self.assertEqual(calls, ["fixture", "fallback"])
                self.assertEqual(result, "fallback done")
                self.assertIsNone(owner._recovery_timer)
            else:
                self.assertEqual(set(calls), {"fixture"})
                self.assertIn("Nothing was replayed", result)
                self.assertEqual(owner.last_exit_reason, "limited")

    @in_worker
    def test_relative_workspace_does_not_escape_or_autoload_python(self):
        import sandbox
        import tools
        parent = self.agent()
        with self.assertRaises(PermissionError):
            sandbox.workspace_path("../state")
        missing = "absent/nested"
        tools.file_tools.read_file(missing + "/note.txt", 1, 1)
        tools.file_tools.list_files(missing)
        tools.file_tools.grep_files("any", missing)
        self.assertFalse((sandbox.WORKSPACE / "absent").exists())
        write = tools.file_tools.write_file("tools/data.py", "raise AssertionError('not an extension')")
        self.assertNotIn("Reloaded", write)
        self.assertNotIn("create one", tools.file_tools.list_tools())
        self.assertEqual(tools._dynamic_fns, {})
        self.assertEqual(sandbox.WORKSPACE, Path(os.environ["OPENCLAWDE_WORKSPACE"]))
        parent._openai_loop = Mock(return_value=("done", "end_turn"))
        parent.respond("you may access /example")
        self.assertEqual(sandbox._extra_allowed, [])
