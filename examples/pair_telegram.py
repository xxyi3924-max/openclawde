"""First-run private chat discovery. No model calls or automatic authorization."""
import json
from pathlib import Path
import re
import secrets
import time

from artifacts import ArtifactError
from telegram import TelegramHandler

CONFIG = Path(__file__).resolve().parents[1] / "config.json"


def pairing_matches(updates, challenge):
    """Update IDs and positive private chat IDs matching the local challenge."""
    matches = []
    for update in updates:
        if not isinstance(update, dict) or type(update.get("update_id")) is not int:
            continue
        msg = update.get("message")
        if not isinstance(msg, dict) or msg.get("text") != challenge or msg.get("forward_origin") or msg.get("via_bot"):
            continue
        chat, sender = msg.get("chat"), msg.get("from")
        if not isinstance(chat, dict) or not isinstance(sender, dict):
            continue
        owner = chat.get("id")
        if (chat.get("type") == "private" and type(owner) is int and owner > 0
                and type(sender.get("id")) is int and sender["id"] == owner
                and sender.get("is_bot") is False):
            matches.append((update["update_id"], owner))
    return matches


def pairing_candidates(updates, challenge):
    return {owner for _, owner in pairing_matches(updates, challenge)}


def discover(result, challenge, timeout=120, clock=time.monotonic):
    """Advance past inspected updates only. No message, config write or tool execution."""
    end = clock() + timeout
    offset = 0
    while clock() < end:
        updates = result("getUpdates", params={"offset": offset, "timeout": 4}, timeout=8)
        if not isinstance(updates, list):
            raise ArtifactError("Unexpected Telegram update format.")
        valid = [u["update_id"] for u in updates if isinstance(u, dict) and type(u.get("update_id")) is int]
        if valid:
            offset = max(offset, max(valid) + 1)
        matches = pairing_matches(updates, challenge)
        owners = {owner for _, owner in matches}
        if len(owners) > 1:
            raise ArtifactError("More than one private chat matched. Restart pairing and keep the new code private.")
        if owners:
            # Acknowledge through the pairing command, not later work even if
            # Telegram delivered it in the same batch.
            matched_offset = max(uid for uid, _ in matches) + 1
            result("getUpdates", params={"offset": matched_offset, "timeout": 0, "limit": 1})
            return owners.pop()
    return None


def main():
    try:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SystemExit("Copy config.example.json to config.json and set telegram_token first.")
    if not isinstance(config, dict) or config.get("allow_from_chat_ids") != []:
        raise SystemExit("Pairing is for first setup only: allow_from_chat_ids must be an empty list.")
    token = config.get("telegram_token")
    if not isinstance(token, str) or not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token):
        raise SystemExit("Set telegram_token in config.json first.")
    challenge = f"/start openclawde-{secrets.randbelow(100_000_000):08d}"
    print("Stop any other process polling this bot. This first-run helper consumes earlier unpaired updates.")
    print("Open your bot's PRIVATE Telegram chat and send this exact text within 2 minutes:")
    print(challenge, flush=True)
    try:
        bot = TelegramHandler(token, [], proxy=config.get("telegram_proxy"))
        if bot.bot_id is None:
            raise ArtifactError("Could not verify the bot. Check its token and network/proxy.")
        owner = discover(bot._result, challenge)
    except ArtifactError as exc:
        raise SystemExit(str(exc)) from None
    if owner is None:
        raise SystemExit("No matching private chat arrived. Run the helper again.")
    print(f"Matched private chat ID: {owner}")
    print(f'Check this is your chat, then set "allow_from_chat_ids": [{owner}] in config.json.')
    print("No permissions were changed. Start python main.py after saving your configuration.")


if __name__ == "__main__":
    main()
