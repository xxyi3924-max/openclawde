"""Provider contracts without SDK credentials, Telegram, or network access."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import MagicMock, Mock

from memory.token_log import log_tokens
from memory.token_tracker import TokenTracker
from model_profiles import BudgetExceeded, RunBudget, resolve_profile, responses_kwargs, usage_counts
from thinking import extract_thinking, get_thinking_kwargs
from provider_adapters import AnthropicAdapter, OpenAIAdapter, ParsedResponse, ToolCall


class ProfilesTests(unittest.TestCase):
    def test_single_model_config_and_named_profile(self):
        old = {"model": "small", "provider": "openai", "openai_api_key": "not-a-key"}
        self.assertEqual(resolve_profile(old), old)
        config = {**old, "default_profile": "offline", "job_limits": {"max_model_calls": 5},
                  "model_profiles": {"offline": {"model": "slow", "context_window": 8192,
                                                 "job_limits": {"max_tool_calls": 3}}},
                  "capabilities": {"thinking": False}}
        result = resolve_profile(config)
        self.assertEqual(result["model"], "slow")
        self.assertEqual(result["job_limits"], {"max_model_calls": 5, "max_tool_calls": 3})
        self.assertEqual(resolve_profile(result), result)
        self.assertNotIn("model_profiles", result)
        self.assertEqual(config["model"], "small")
        self.assertEqual(resolve_profile(config, "offline"), result)

    def test_provider_switch_does_not_reuse_other_endpoint_or_helper_models(self):
        config = {"provider": "minimax", "model": "m", "openai_base_url": "https://first.invalid",
                  "compaction_model": "m", "model_profiles": {"other": {"provider": "openai", "model": "x"}}}
        other = resolve_profile(config, "other")
        self.assertNotIn("openai_base_url", other)
        self.assertEqual(other["compaction_model"], "x")

    def test_bad_profiles_reject_without_echoing_values(self):
        for profile in ({"openai_api_key": "sensitive"}, {"capabilities": {"tools": "no"}},
                        {"context_window": 1000, "output_reserve": 1000}, {"job_limits": {"max_total_tokens": True}},
                        {"provider": "openai", "model": "m", "reasoning_effort": "high"}):
            with self.subTest(profile=tuple(profile)), self.assertRaises(ValueError) as rejected:
                resolve_profile({"model_profiles": {"bad": profile}}, "bad")
            self.assertNotIn("sensitive", str(rejected.exception))
        with self.assertRaisesRegex(ValueError, "Unknown model profile"):
            resolve_profile({}, "missing")

    def test_unknown_named_model_does_not_inherit_large_window(self):
        config = {"model": "large", "context_window": 900000, "model_profiles": {"small": {"model": "unlisted"}}}
        self.assertEqual(resolve_profile(config, "small")["context_window"], 8192)
        self.assertEqual(resolve_profile(config)["context_window"], 900000)

    def test_anthropic_request_cap_fits_configured_context(self):
        config = resolve_profile({"model": "p", "provider": "anthropic", "context_window": 4096, "output_reserve": 256})
        self.assertEqual(config["max_output_tokens"], 256)
        with self.assertRaisesRegex(ValueError, "room for an answer"):
            resolve_profile({**config, "thinking_budget": 1024})

    def test_explicit_context_for_unknown_model(self):
        tracker = TokenTracker.from_config({"model": "unlisted", "context_window": 2048, "output_reserve": 128})
        tracker.update({"input_tokens": 3, "output_tokens": 1})
        self.assertFalse(tracker.should_warn("unlisted"))
        tracker.update({"input_tokens": 1750, "output_tokens": 2})
        self.assertTrue(tracker.should_compact("unlisted"))
        self.assertEqual(tracker.output_tokens, 3)
        self.assertFalse(tracker.is_blocking("unlisted"))
        tracker.reset()
        self.assertFalse(tracker.should_compact("unlisted"))


class MeterTests(unittest.TestCase):
    def test_usage_counts_do_not_double_count_openai_cache(self):
        sample = Obj(prompt_tokens=50, completion_tokens=6, prompt_tokens_details=Obj(cached_tokens=37))
        self.assertEqual(usage_counts(sample), {"input": 50, "output": 6, "cache_read": 37, "cache_write": None, "total": 56})
        sample = {"input_tokens": 3, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 20, "output_tokens": 2}
        self.assertEqual(usage_counts(sample)["total"], 75)
        self.assertIsNone(usage_counts({})["total"])

    def test_shared_admissions_are_atomic(self):
        budget = RunBudget({"max_model_calls": 3, "max_tool_calls": 7})
        def admit(fn):
            try:
                fn()
                return 1
            except BudgetExceeded:
                return 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            self.assertEqual(sum(pool.map(admit, [budget.before_model_call] * 60)), 3)
            self.assertEqual(sum(pool.map(admit, [budget.before_tool_call] * 60)), 7)
        self.assertEqual(budget.snapshot()["tool_calls"], 7)

    def test_accounting_is_after_response_and_deadline_is_monotonic(self):
        now = [10.0]
        budget = RunBudget({"max_wall_seconds": 4, "max_total_tokens": 8}, clock=lambda: now[0])
        budget.before_model_call()
        budget.record_usage({"input_tokens": 6, "output_tokens": 2})
        with self.assertRaises(BudgetExceeded):
            budget.before_tool_call()
        self.assertEqual(budget.snapshot()["reported_tokens"], 8)
        now[0] += 4
        with self.assertRaisesRegex(BudgetExceeded, "wall-time"):
            budget.check()

    def test_missing_usage_fails_closed_if_capped(self):
        budget = RunBudget({"max_total_tokens": 8})
        budget.before_model_call()
        with self.assertRaisesRegex(BudgetExceeded, "omitted"):
            budget.record_usage(None)
        with self.assertRaisesRegex(BudgetExceeded, "omitted"):
            budget.before_model_call()
        unlimited = RunBudget({})
        unlimited.before_model_call()
        unlimited.record_usage(None)
        self.assertEqual(unlimited.snapshot()["usage_reports"], 0)

    def test_log_writes_counts_not_messages_or_cost_claims(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "usage.jsonl"
            log_tokens(path, 1, "end_turn", {"prompt_tokens": 19, "completion_tokens": 2},
                       [{"role": "user", "content": "private prompt"}])
            entry = json.loads(path.read_text())
            self.assertEqual(entry["reported_total"], 21)
            self.assertNotIn("billable_input", entry)
            self.assertNotIn("private prompt", path.read_text())


class AdapterTests(unittest.TestCase):
    @staticmethod
    def fake_chat():
        client = Mock()
        completion = Obj(content="answer", tool_calls=[], reasoning_content="private reasoning")
        client.chat.completions.create.return_value = Obj(choices=[Obj(message=completion, finish_reason="stop")], usage=Obj(total_tokens=3))
        return client

    def test_unknown_endpoint_gets_no_guessed_fields_or_reasoning_previews(self):
        client = self.fake_chat()
        send = Mock()
        adapter = OpenAIAdapter({"thinking_budget": 4000}, "openai", "local", "http://example.invalid", send)
        parsed = adapter.call(client, "local", "", [], [])
        self.assertEqual(client.chat.completions.create.call_args.kwargs, {"messages": [], "model": "local"})
        self.assertEqual(parsed.text, "answer")
        send.assert_not_called()

    def test_tagged_output_not_replayed_as_visible_answer(self):
        client = self.fake_chat()
        msg = client.chat.completions.create.return_value.choices[0].message
        msg.reasoning_content = None
        msg.content = "<think>private reasoning</think>answer"
        adapter = OpenAIAdapter({}, "openai", "x", "")
        parsed = adapter.call(client, "x", "", [], [])
        self.assertEqual(adapter.make_assistant_message(parsed)["content"], "answer")

    def test_declared_reasoning_controls_match_both_openai_routes(self):
        config = resolve_profile({"provider": "openai", "model": "p", "capabilities": {"reasoning_effort": True},
                                  "reasoning_effort": "low", "max_output_tokens": 900})
        adapter = OpenAIAdapter(config, "openai", "p", "")
        client = self.fake_chat()
        adapter.call(client, "p", "", [], [])
        self.assertEqual(client.chat.completions.create.call_args.kwargs, {
            "model": "p", "messages": [], "reasoning_effort": "low", "max_completion_tokens": 900})
        self.assertEqual(responses_kwargs(config, "p"), {"reasoning": {"effort": "low"}, "max_output_tokens": 900})
        self.assertEqual(responses_kwargs(config, "fallback"), {})

    def test_gateway_decides_reasoning_dialect_not_model_name(self):
        self.assertEqual(get_thinking_kwargs("openai", "deepseek/model", "https://openrouter.ai/api/v1", 1024),
                         {"extra_body": {"reasoning": {"max_tokens": 1024}}})
        self.assertEqual(get_thinking_kwargs("openai", "deepseek/model", "https://local.invalid/deepseek", 1024), {})

    def test_tool_exchange_replays_only_provider_specific_fields_in_memory(self):
        msg = Obj(content=None, reasoning_content="opaque", reasoning_details=[{"type": "unknown", "data": "saved"}],
                  tool_calls=[Obj(id="A", function=Obj(name="inspect", arguments="{}"))])
        parsed = ParsedResponse("tool_use", "", None, [ToolCall("A", "inspect", {})], None, msg)
        for host, returned in (("api.deepseek.com", "reasoning_content"), ("openrouter.ai", "reasoning_details"),
                               ("other.invalid", None)):
            adapter = OpenAIAdapter({}, "openai", "p", "https://" + host)
            entry = adapter.make_assistant_message(parsed)
            self.assertEqual(set(entry) - {"role", "content", "tool_calls"}, {returned} if returned else set())
            if returned:
                self.assertEqual(entry[returned], getattr(msg, returned))
            self.assertEqual(adapter.build_messages_from_history([entry], 10), [])

    def test_only_leading_reasoning_blocks_are_hidden(self):
        message = Obj(content="Use <think> tags </think> literally.")
        self.assertEqual(extract_thinking(message, "openai", "local", "")[1], message.content)
        self.assertEqual(extract_thinking(Obj(content="<think>private"), "openai", "local", "")[1], "")
        self.assertEqual(extract_thinking(Obj(content="<think>private</think>OK", reasoning_content="trace"),
                                          "openai", "local", "")[1], "OK")

    def test_rejection_does_not_implicitly_repeat_request(self):
        client = self.fake_chat()
        client.chat.completions.create.side_effect = ValueError("unknown_parameter")
        adapter = OpenAIAdapter({"thinking_budget": 1024}, "minimax", "m", "")
        with self.assertRaises(ValueError):
            adapter.call(client, "m", "", [], [])
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_signed_blocks_stay_associated_after_pruning(self):
        adapter = AnthropicAdapter({"model": "p", "capabilities": {"prompt_caching": False}})
        client = MagicMock()
        block = Obj(type="thinking", thinking="private", signature="signature")
        blocks = [block, Obj(type="redacted_thinking", data="opaque"),
                  Obj(type="tool_use", name="inspect", input={}, id="A")]
        resp = Obj(content=blocks, stop_reason="tool_use", usage=Obj(input_tokens=1, output_tokens=1))
        client.messages.stream.return_value.__enter__.return_value.get_final_message.return_value = resp
        parsed = adapter.call(client, "p", adapter.build_system("system"), [], [])
        assistant = adapter.make_assistant_message(parsed)
        history = [assistant, *adapter.make_tool_result_messages(parsed.tool_calls, {"A": "x" * 500})]
        adapter.prune_messages(history, keep_recent=0)
        self.assertEqual(history[0], assistant)
        self.assertEqual(history[1]["content"][0]["tool_use_id"], "A")
        self.assertLess(len(history[1]["content"][0]["content"]), 500)
        self.assertNotIn("cache_control", client.messages.stream.call_args.kwargs["system"][0])

    def test_chat_finish_reasons_never_execute_partial_calls(self):
        adapter = OpenAIAdapter({}, "openai", "p", "")
        client = self.fake_chat()
        choice = client.chat.completions.create.return_value.choices[0]
        incomplete = Obj(id="A", function=Obj(name="write", arguments="{"))
        valid = Obj(id="B", function=Obj(name="write", arguments="{}"))
        for reason, calls, expected in [("length", [incomplete], "limited"), ("length", [], "limited"),
                                        ("content_filter", [valid], "error"), (None, [], "error"),
                                        ("tool_calls", [], "error"), ("stop", [valid], "error"),
                                        ("tool_calls", [valid, incomplete], "error"),
                                        ("tool_calls", [valid], "tool_use"), ("stop", [], "end_turn")]:
            with self.subTest(reason=reason, expected=expected):
                choice.finish_reason, choice.message.tool_calls = reason, calls
                parsed = adapter.call(client, "p", "", [], [])
                self.assertEqual(parsed.stop_reason, expected)
                self.assertEqual(len(parsed.tool_calls), int(expected == "tool_use"))
                self.assertIsNotNone(parsed.usage)

    def test_anthropic_finish_reason_gates_all_call_blocks(self):
        adapter = AnthropicAdapter({})
        client = MagicMock()
        for reason, expected in (("max_tokens", "limited"), ("model_context_window_exceeded", "limited"),
                                 ("refusal", "error"), ("end_turn", "error"), ("tool_use", "tool_use")):
            resp = Obj(content=[Obj(type="tool_use", name="write", input={}, id="A")], stop_reason=reason, usage=None)
            client.messages.stream.return_value.__enter__.return_value.get_final_message.return_value = resp
            parsed = adapter.call(client, "p", [], [], [])
            self.assertEqual(parsed.stop_reason, expected)
            self.assertEqual(len(parsed.tool_calls), int(expected == "tool_use"))

    def test_results_match_request_ids_not_completion_order(self):
        adapter = OpenAIAdapter({}, "openai", "p", "")
        calls = [ToolCall("A", "one", {}), ToolCall("B", "two", {})]
        rows = adapter.make_tool_result_messages(calls, {"B": "second", "A": "first"})
        self.assertEqual([(m["tool_call_id"], m["content"]) for m in rows], [("A", "first"), ("B", "second")])
        duplicate = ParsedResponse("tool_use", "", None, [calls[0], calls[0]], None)
        self.assertEqual((duplicate.stop_reason, duplicate.tool_calls), ("error", []))


if __name__ == "__main__":
    unittest.main()
