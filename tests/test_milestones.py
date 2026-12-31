"""Offline checks for explicit status updates and their admission policy."""
from concurrent.futures import ThreadPoolExecutor
import unittest

from job_worker import MilestoneGate


class MilestonesTests(unittest.TestCase):
    def test_rate_limit_total_bound_and_stop(self):
        now = [0]
        stopped = [False]
        sent = []
        gate = MilestoneGate({}, lambda event, **fields: sent.append((event, fields)),
                             lambda: stopped[0], clock=lambda: now[0])
        self.assertIn("queued for", gate.report("First checkpoint"))
        now[0] = 9
        self.assertIn("at most 8", gate.report("Too soon"))
        for i in range(1, 8):
            now[0] = i * 10
            self.assertIn("queued for", gate.report(f"Checkpoint {i}"))
        now[0] = 100
        self.assertIn("at most 8", gate.report("Ninth"))
        stopped[0] = True
        self.assertIn("stopping", gate.report("Late"))
        self.assertEqual(len(sent), 8)
        self.assertEqual(sent[0], ("milestone", {"text": "First checkpoint"}))

    def test_unsafe_or_oversized_updates_do_not_consume_quota(self):
        sent = []
        gate = MilestoneGate({"openai_api_key": "fixture-secret"}, lambda *a, **kw: sent.append(kw), lambda: False)
        for text in (None, "", " ", "fixture-secret", "abc\u202e hidden", "\ud800", "🙂" * 301):
            with self.subTest(text=repr(text)):
                self.assertIn("No progress update queued", gate.report(text))
        self.assertFalse(sent)
        self.assertIn("queued for", gate.report("中文进度\n已完成三项。"))
        self.assertEqual(len(sent), 1)

    def test_concurrent_calls_cannot_spam_and_failed_ipc_is_not_accepted(self):
        sent = []
        gate = MilestoneGate({}, lambda *a, **kw: sent.append(kw), lambda: False)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(gate.report, (f"Update {i}" for i in range(32))))
        self.assertEqual(len(sent), 1)
        def failed(*args, **kwargs):
            raise BrokenPipeError()
        gate = MilestoneGate({}, failed, lambda: False)
        self.assertIn("controller unavailable", gate.report("Lost connection"))
        self.assertEqual(gate.count, 0)


if __name__ == "__main__":
    unittest.main()
