"""
Session identity — mirrors Claude Code's STATE singleton + QueryEngine split.

A Session holds the three objects that define a single conversation:
history, token tracker, and task store. On /clear, Agent creates a new
Session (fresh UUID, empty history) rather than mutating the old one.
"""

import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from runtime_paths import MANAGED, PROJECT_DIR, STATE_DIR

from memory.history import ConversationHistory
from memory.token_tracker import TokenTracker


@dataclass
class Session:
    session_id: str
    started_at: float
    history: ConversationHistory
    token_tracker: TokenTracker
    # task_store is injected after construction (circular import avoidance)
    task_store: object  # TaskStore

    @staticmethod
    def new(config: dict, history_file: Path | None = None, task_store=None) -> "Session":
        from memory.tasks import TaskStore

        history = ConversationHistory(
            history_file or STATE_DIR / "conversation.json",
            max_history=config.get("max_history", 100),
        )
        token_tracker = TokenTracker.from_config(config)
        if task_store is None:
            from tools.task_tools import set_store
            task_db = STATE_DIR / "tasks.db" if MANAGED else PROJECT_DIR / config.get("task_db", "memory/tasks.db")
            task_store = TaskStore(task_db)
            set_store(task_store)

        return Session(
            session_id=str(uuid.uuid4()),
            started_at=time.time(),
            history=history,
            token_tracker=token_tracker,
            task_store=task_store,
        )
