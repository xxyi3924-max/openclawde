import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from examples.demo_preview import Interaction, render_preview

ROOT = Path(__file__).resolve().parents[1]


class DemoPreviewTests(unittest.TestCase):
    def test_preview_escapes_every_field(self):
        replay = render_preview([
            Interaction("<script>bad()</script>", "<img src=x onerror=bad()>",
                        ("<button>x</button>",), "<b>file</b>", "<hr>quote"),
        ])
        self.assertIn("&lt;script&gt;bad()&lt;/script&gt;", replay)
        self.assertIn("&lt;img src=x onerror=bad()&gt;", replay)
        self.assertIn("&lt;button&gt;x&lt;/button&gt;", replay)
        self.assertIn("&lt;b&gt;file&lt;/b&gt;", replay)
        self.assertIn("&lt;hr&gt;quote", replay)
        self.assertNotIn("<img", replay)
        self.assertNotIn("<button>", replay)
        self.assertNotIn("<script", replay)
        self.assertIn('default-src \'none\'', replay)

    def test_demo_runs_offline_and_does_not_execute_home_integrations(self):
        with tempfile.TemporaryDirectory() as root:
            home = Path(root)
            claude = home / ".claude"
            claude.mkdir()
            marker = home / "integration-ran.txt"
            # An actual user hook or MCP server must never execute in the demo.
            payload = f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')"
            command = f"{shlex.quote(sys.executable)} -c {shlex.quote(payload)}"
            (claude / "hooks.json").write_text(json.dumps({
                "hooks": {"PreToolUse": [{"command": command}]},
            }), encoding="utf-8")
            (claude / "mcp.json").write_text(json.dumps({
                "mcpServers": {"fixture": {"command": sys.executable, "args": ["-c", payload]}},
            }), encoding="utf-8")
            output = home / "preview.html"
            run = subprocess.run(
                [sys.executable, "-m", "examples.offline_demo", "--html", str(output)],
                cwd=ROOT, env={**os.environ, "HOME": root, "USERPROFILE": root,
                               "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True,
                encoding="utf-8", timeout=60,
            )
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertFalse(marker.exists(), "An operator integration executed in the demo")
            self.assertNotIn("[Tokens", run.stdout)
            self.assertNotIn("[Skills]", run.stdout)
            self.assertIn("PASS · two independent jobs, one linked follow-up", run.stdout)
            replay = output.read_text(encoding="utf-8")
            for expected in ("Mean: 26.5", "Mean: 24.0", "Update · ", "Tap: Approve once",
                             "Tap: Get checklist.md", "Tap: Get steady-state.md", "Reply to:",
                             "scripted model responses", "- [ ] Label warm-up samples",
                             "Reattach any file needed; the follow-up gets this result, not the files."):
                self.assertIn(expected, replay)
            self.assertEqual(replay.count("Tap: Approve once"), 3)


if __name__ == "__main__":
    unittest.main()
