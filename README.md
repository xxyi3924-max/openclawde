# openclawde

An autonomous AI agent that runs on your Mac and is controlled via Telegram. Built in Python, inspired by the architecture of Claude Code.

---

## What it does

Send a task over Telegram, then send another one without interrupting the first. Each job has its own process, history, work directory, status, and usage counters. For complex tasks, it can still spin up worker agents and coordinate them.

- Check progress, stop a specific job, or start a follow-up from its saved result.
- Attach a file to a new task and retrieve the finished outputs.
- Select a named model profile with per-job limits.
- Review pending tool approvals. After a restart, jobs which had begun work or were staging inputs are marked interrupted; never-started queued jobs may run normally.

This is a personal, self-hosted assistant, not a multi-tenant execution sandbox.

### A small experiment

Send two files from your phone and keep both jobs moving:

> 📎 temperatures.csv — Summarize the sensor readings.
>
> 📎 project.md — Turn my experiment notes into a checklist.

Openclawde reads the data in separate jobs, reports a meaningful milestone,
and asks before writing each report. Tap the download button to get a finished
file, or **reply** to its result with “Exclude the warm-up reading and recalculate”
(attach the CSV again for the follow-up).

Try this exact interaction locally in the offline demo below, including the
approval prompts. No bot, model credentials or user files are required.

---

## Try it first

Clone and install:
```bash
git clone https://github.com/xxyi3924-max/openclawde
cd openclawde
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then try it without connecting to any service:

```bash
python -m examples.offline_demo
python -m examples.offline_demo --html demo.html
```

The first command prints the demo chat; the optional second command saves a
mobile-friendly, read-only replay. Open `demo.html` in any browser. The actual
job processes and tools run locally with scripted model responses, synthetic
data and a simulated Telegram transport. The demo approves only its own
synthetic report writes; real jobs ask you. It skips your configured MCP
servers and hooks.

## Connect your Telegram bot

**1. Create your config**
```bash
cp config.example.json config.json
```

Create a bot using Telegram's @BotFather, and put its token and your model API
key in the local, git-ignored `config.json`. The example uses MiniMax. These
are the relevant fields to fill in:
```json
{
  "telegram_token": "your-telegram-bot-token",
  "minimax_api_key": "your-minimax-api-key",
  "allow_from_chat_ids": []
}
```

**2. Allow your private chat**

If you already know your numeric private chat ID, set
`"allow_from_chat_ids": [123456789]` using your real ID. Otherwise, leave the
list empty and run:

```bash
python -m examples.pair_telegram
```

Stop other processes polling this bot first. Send the locally printed
`/start openclawde-...` challenge to your bot in a private chat within two
minutes. Check the returned chat ID and add it to the allowlist yourself.
Pairing changes no config or permissions; it consumes earlier updates, so
use it only for first setup. An empty allowlist never accepts jobs.

**3. Run**
```bash
python main.py
```

Send `/start` to your bot for a short introduction, then try a task.

**Using another provider?** Set both `provider` and `model`, the matching API
key, and any `fallback_model`, `compaction_model` and `dream_model` to
models on that same provider. For example, the included MiniMax helper
model names must not be sent to an Anthropic API. Set the helper models
to your selected model if you don't have a separate preferred model.
Adjust model-specific thinking, output and context settings as needed.
The included `bounded` profile inherits your base model and provider.
Configure a Telegram proxy only if you need one.

---

## Config reference

| Key | Example value | Description |
|---|---|---|
| `provider` | `"minimax"` | `"anthropic"`, `"openai"`, or `"minimax"` |
| `model` | `"MiniMax-M2.7"` | Model to use |
| `allow_from_chat_ids` | required | Positive numeric private Telegram chat IDs; no group chats |
| `max_running_jobs` | `2` | Maximum concurrent top-level jobs (1–16) |
| `job_stop_grace_seconds` | `5` | Time for cooperative stop before the controller terminates an unresponsive worker |
| `job_state_dir` | `.openclawde/` | Local private data, not a repository or sync folder; one bot per directory |
| `auto_approve_level` | `"LOW"` | Managed jobs always request approval for MEDIUM/HIGH operations; no unattended approval escalation |
| `model_profiles` | optional | Named model settings and admission limits |
| `default_profile` | optional | Profile for new jobs when none is selected explicitly |
| `context_window` | model/profile dependent | Configured token capacity used for compaction decisions |
| `compaction_keep_recent` | `10` | How many recent messages to keep after compaction |
| `dream_enabled` | `true` (legacy) | autoDream library setting; managed jobs do not schedule it automatically |
| `dream_interval_hours` | `24` (legacy) | Min hours between legacy dream cycles |
| `dream_min_sessions` | `5` (legacy) | Min sessions before legacy dreaming |
| `fallback_model` | optional | Explicitly configured fallback on rate limit |
| `thinking_budget` | `0` | Extended thinking budget where the configured provider supports it |

---

## Telegram commands

| Command | Effect |
|---|---|
| `/new [--profile NAME] PROMPT` | Start a fresh job (plain text works too) |
| `/jobs` / `/tasks` | List active jobs first, then recently finished jobs |
| `/job ID` | Show status, settings, input files, last step, result, and recorded outputs |
| `/tokens [ID]` | Provider-reported usage for the selected job |
| `/profiles` | List configured model profiles and the default |
| `/settings` | Show the modes selected for future jobs |
| `/steer ID INSTRUCTION` | Queue an instruction for that running job at its next model checkpoint |
| `/stop ID` | Request cancellation of that job only |
| `/resume ID` | Start a read-only review of an earlier outcome; never blindly replay |
| `/follow ID PROMPT` | Start a related job with bounded previous prompt/result context |
| `/files ID` | Show recorded output files, with one-tap downloads for the first eight |
| `/file ID FILENAME` | Retrieve one recorded output belonging to your job |
| `/plan` / `/execute` | Select planning/execution mode for future jobs |
| `/coord` / `/agent` | Select coordinator/normal mode for future jobs |
| `/agents` | List bundled agent types |
| `/clear` | Explain fresh-job behavior; does not delete saved jobs |
| `/<skill> [args]` | Run a skill as a new job |

**On mobile:** tap **View job** on the queue confirmation. A finished job
with one output has a direct download button; multiple outputs open a
file list. Reply to a queued job's card once it is running to send an
adjustment, or reply to its final result to start a new linked job. The
commands remain available if you want to give a job ID explicitly.
Reply with exactly `stop` (without a file) to a known job card to stop
that job; this is not a new task or steering instruction.
IDs can be shortened to the first eight or more hex characters if unique
within your chat (an ambiguous prefix is rejected). Full IDs always work.
The final message is the saved result, not a guarantee that all requested
actions succeeded.

Use `/steer` (or a text reply to a running job card) to adjust a running
job without interrupting another; the job view reports whether the update
reached the next model checkpoint, not whether the model followed the
instruction. It does not change an already pending approval, and
unconfirmed instructions are not replayed after restart. A standalone
plain message always creates a new job. Replies to unmapped messages do
not silently start jobs: use `/new` to start from scratch or `/follow`
to name an earlier job. A follow-up gets a new workspace and bounded
previous-result context, not wholesale access to old history or files.
Reattach a chosen file if needed, after the earlier job has finished.

Managed jobs may report explicit milestones during longer tasks (up to
eight, at least ten seconds apart). This is deliberate progress reporting,
not a stream of private thinking or tool arguments. Approvals still
show the operation that needs your consent.

### Files

Attach a document or image with a task caption. You can also attach it with a `/follow ID INSTRUCTIONS` caption to give the next job new input from your phone. TXT, Markdown, CSV, PDF, JPEG, PNG and WebP are accepted up to 8 MiB. Files are staged into the job's `inputs/` directory. The model can produce files in `outputs/`, which you can retrieve using `/file`. The output list accepts simple regular files (TXT, Markdown, CSV, JSON, PDF and supported images) within the same size limit. Transfer support is not PDF parsing, OCR or image understanding; those need an appropriate model or local tool.

### Model profiles and limits

Use the optional `model_profiles` mapping in config.example.json, for example:

```json
{
  "model_profiles": {
    "bounded": {
      "job_limits": {
        "max_model_calls": 12,
        "max_tool_calls": 32,
        "max_wall_seconds": 600,
        "max_total_tokens": 120000
      }
    }
  }
}
```

Use `/new --profile bounded Summarize this data`. The example sets limits
without changing providers or models. You can define other model-specific
profiles with their own `provider`, `model`, `context_window`,
`output_reserve` and supported `capabilities`; do not assume all providers
accept the same parameters. A named profile without a known capacity uses a
conservative planning ceiling unless you configure one. Capacity is a planning
budget, not a claim about the model's maximum context. Subagents inherit the
job’s selected model and share its budget; per-child profile selection is
deferred. Limits count logical requests, tools, admission time and
provider-reported usage, not money. Token limits are checked against
reported counts, so an in-flight call can exceed the limit. After a tool or
instruction checkpoint, a model failure or rate limit does not automatically
replay the original request against a fallback model. Use `/resume` to review
what may have already happened. Stop first requests cooperative cancellation;
after a bounded grace period the controller terminates an unresponsive worker.
This does not undo actions or guarantee termination of every external process
spawned by an authorized tool.

---

## Tools

| Category | Tools |
|---|---|
| Files | `write_file`, `edit_file`, `read_file`, `grep_files`, `list_files`, `list_tools` |
| Execution | `run_python`, `run_shell` |
| Web | `web_search`, `fetch_url`, `start_web_server`, `stop_web_server` |
| Memory | `write_note`, `read_notes`, `delete_note` |
| Tasks | `create_task`, `update_task`, `complete_task`, `get_task`, `claim_task`, `block_task`, `list_tasks` |
| Multi-agent | `run_agent`, `get_agent_output`, `send_to_agent`, `stop_agent`, `list_agents` |
| Skills | `invoke_skill` |
| Communication | `send_message` for explicit, rate-limited job milestones (root agent only) |

Plus any tools loaded from MCP servers (see below).

---

## Multi-agent / coordinator mode

Send `/coord` to switch future execution jobs into coordinator mode. The root is restricted to coordination tools and delegates implementation:

1. Breaks the task into subtasks with `create_task()`
2. Spawns worker agents with `run_agent()` (background or blocking)
3. Sends follow-up instructions mid-task with `send_to_agent()`
4. Stops workers that go off track with `stop_agent()`
5. Synthesizes results and reports back to you

Planning mode takes precedence over coordination; `/execute` re-enables the chosen role for future jobs. Use `/follow` to act on a completed plan. Top-level jobs use separate spawned processes. Within a job, coordinator workers still use the existing threads and share the job's allowed workspace, task tracker and budget, but keep separate dialogue history. They cannot recursively spawn more workers. Managed parallel tools and background workers have bounded concurrency. Do not assign overlapping file edits to workers within one job.

---

## Skills

Skills are `.md` files that define reusable prompt templates. In Telegram, `/skill_name [args]` expands the template into a new job. The `invoke_skill` tool uses the skill context described below.

**Bundled skills:** `commit`, `debug`, `explain`, `review`

**Add your own:** drop a `.md` file in `skills/local/`:

```markdown
---
name: myskill
description: Does my thing
argument-hint: "[what to pass]"
context: inline
---

Do the following task using $ARGUMENTS.
Step 1: ...
```

`context: inline` — runs in the current conversation.
`context: fork` — spawns a sub-agent when invoked via the tool. In managed mode, its optional `allowed-tools` narrows the already permitted child tool set; it never expands permissions. Telegram slash shortcuts and inline skill templates are prompt macros, not permissions.

---

## MCP servers

openclawde supports the [Model Context Protocol](https://modelcontextprotocol.io) — connect external tool servers (GitHub, Postgres, filesystem, etc.) and their tools appear automatically in the agent's tool list as `mcp__{server}__{tool}`.

Copy `mcp.json.example` to `mcp.json` and fill in your servers:

```json
{
  "mcpServers": {
    "github": {
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": { "GITHUB_PERSONAL_ACCESS_TOKEN": "ghp_..." }
    }
  }
}
```

Project-level `mcp.json` takes priority over `~/.claude/mcp.json`.

---

## Memory

The agent retains information within a job through three original memory layers:

- **Notes** — the agent calls `write_note()` at the end of tasks to record what it learned
- **MEMORY.md** — a consolidated summary file (≤200 lines) generated by the background DreamConsolidator and injected into every system prompt
- **Task history** — active tasks are always visible in the system prompt

**autoDream** is retained as a legacy consolidation component. Managed jobs keep job-local notes and context but do not automatically schedule background consolidation, import another job’s private history, or run a global autonomous goal. Shared memory and scheduling are deliberately deferred. Old `memory/` and `workspace/` files stay untouched; back them up before migration and selectively reattach material you want to use in a new job.

### Recovery and boundaries

Job data lives under `.openclawde/` by default, with a small SQLite job ledger and per-job state/workspace directories. Use a distinct state directory for each Telegram bot so job cards remain scoped to the right bot. Back up the state directory only when the controller and its jobs are stopped. Previously running, stopping or staging jobs are marked interrupted on controller restart; queued jobs have never executed and remain queued. `/resume` starts a read-only review, not an exact execution continuation. No old approval is reused. A previous tool action may have completed even if no terminal result was saved. A job-local web preview does not persist after its worker exits.

Approval previews must show the full operation; oversized or sensitive arguments are rejected with an explanation instead of silently truncating them. Network requests to Telegram are still synchronous at the controller, so a slow connection or file transfer can delay command polling. File helpers enforce a workspace path boundary; shell/Python and trusted local integrations run with the host user's operating-system privileges. Process and directory separation **is not an OS sandbox**. Do not expose this to untrusted users, host it with powerful credentials, or configure untrusted hooks or MCP servers. Use isolated OS accounts or containers when stronger confinement is needed. Managed jobs do not automatically execute agent-authored dynamic Python extensions. Legacy autonomous goal/self-task tools are not offered because the controller does not silently schedule their work.

### Offline tests

```bash
python -m unittest discover -s tests -v
```

The deterministic tests use temporary directories, synthetic inputs, and fake model/Telegram clients. They do not require a real Bot token or model API key. Live provider and mobile Telegram checks require an intentionally configured test account. The offline replay above exercises two independent jobs and a native-reply follow-up, including milestones, approvals and file retrieval.

---

## Architecture

```
main.py          Telegram polling, owner-scoped controller
jobs.py          SQLite job ledger and admission state
job_worker.py    Spawned worker, job-local IPC and approvals
artifacts.py     Bounded, explicit per-job file transfers
model_profiles.py  Model settings and usage admission
runtime_paths.py   State/workspace selection at worker startup
agent.py         Core agent class, all provider loops (Anthropic / OpenAI)
coordinator.py   Coordinator mode system prompt and tool config
mcp_manager.py   MCP client (persistent async stdio/sse sessions)
sandbox.py       Workspace path policy for file helpers
telegram.py      Telegram HTTP wrapper, inline keyboards

memory/
  history.py     ConversationHistory with compaction
  tasks.py       TaskStore (SQLite WAL, bidirectional deps, atomic claim)
  dream.py       DreamConsolidator (background memory consolidation)

tools/
  agent_registry.py   Per-agent abort events, message queues, progress tracking
  agent_tool.py       run_agent, send_to_agent, stop_agent, list_agents
  skill_tool.py       invoke_skill
  file_tools.py       File I/O (strict unique-match edit)
  exec_tools.py       Python + shell execution (host privileges)
  ...

skills/
  examples/      Bundled skills
  local/         Your custom skills (git-ignored)
```

---

## Acknowledgement

Architecture patterns ported from [Claude Code](https://claude.ai/claude-code) (Anthropic).
