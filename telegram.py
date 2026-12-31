import re
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

import requests

from artifacts import Attachment, ArtifactError, check_input, check_size, read_output, save_input


def message_chunks(text, max_len=4000):
    """Leave room for page labels; keep astral Unicode characters intact."""
    chunks = []
    start = units = 0
    for i, char in enumerate(text):
        size = 2 if ord(char) > 0xffff else 1
        if units + size > max_len and i > start:
            chunks.append(text[start:i])
            start, units = i, 0
        units += size
    if start < len(text):
        chunks.append(text[start:])
    return chunks


@dataclass(frozen=True)
class TelegramMessage:
    update_id: int
    chat_id: int
    text: str
    attachment: Attachment | None = None
    reply_to_message_id: int | None = None  # None: standalone; 0: unverifiable reply


@dataclass(frozen=True)
class TelegramCallback:
    update_id: int
    chat_id: int
    data: str
    query_id: str


class TelegramHandler:
    """Poll Telegram for updates from explicitly allowed private chats."""

    def __init__(self, token: str, allowed_chat_ids: list[int] = None, proxy: str = None):
        # Bot tokens can rotate. Only the public numeric bot ID before the
        # colon identifies this bot's chat/message namespace.
        token_id, separator, _ = token.partition(":")
        self.bot_id = None  # only bind persistent state after getMe confirms the identity
        self.base = f"https://api.telegram.org/bot{token}"
        self.file_base = f"https://api.telegram.org/file/bot{token}"
        self.allowed_chat_ids = {c for c in (allowed_chat_ids or []) if type(c) is int and c > 0}
        self.offset = 0
        self._last_chat_id: int | None = None

        self.session = requests.Session()
        if proxy:
            self.session.proxies = {"http": proxy, "https": proxy}
            self.session.headers["Connection"] = "close"
        try:
            identity = self._result("getMe")
            bot_id = identity.get("id") if isinstance(identity, dict) else None
            if (not separator or type(bot_id) is not int or bot_id <= 0 or str(bot_id) != token_id
                    or identity.get("is_bot") is not True):
                raise ArtifactError("Telegram did not confirm the configured bot identity.")
            self.bot_id = str(bot_id)
            print("[Telegram] Bot ready." if self.allowed_chat_ids else
                  "[Telegram] No allowed chat IDs; no messages will be accepted.")
        except ArtifactError:
            print("[Telegram] Could not verify bot configuration.")

    def _result(self, method, *, post=False, **kwargs):
        # Bot API URLs contain the secret. Never echo response bodies, request
        # URLs or exceptions (including from proxies); don't follow redirects.
        request = self.session.post if post else self.session.get
        try:
            with request(f"{self.base}/{method}", allow_redirects=False,
                         timeout=kwargs.pop("timeout", 10), **kwargs) as response:
                if response.status_code == 200:
                    body = response.json()
                    if isinstance(body, dict) and body.get("ok") is True and "result" in body:
                        return body["result"]
        except (requests.RequestException, ValueError):
            pass
        raise ArtifactError(f"Telegram {method} failed.")

    def _allowed(self, chat_id) -> bool:
        return type(chat_id) is int and chat_id in self.allowed_chat_ids

    def _owner(self, chat, sender):
        if not isinstance(chat, dict) or not isinstance(sender, dict):
            return None
        chat_id = chat.get("id")
        if (chat.get("type") == "private" and self._allowed(chat_id)
                and type(sender.get("id")) is int and chat_id == sender["id"]
                and sender.get("is_bot") is not True):
            return chat_id
        return None

    def _event(self, update):
        uid = update["update_id"]
        cq = update.get("callback_query")
        if isinstance(cq, dict):
            message = cq.get("message")
            if cq.get("inline_message_id") or not isinstance(message, dict):
                return None
            owner = self._owner(message.get("chat"), cq.get("from"))
            data, qid = cq.get("data"), cq.get("id")
            if (owner and isinstance(data, str) and 0 < len(data.encode("utf-8")) <= 64
                    and isinstance(qid, str) and qid):
                return TelegramCallback(uid, owner, data, qid)
            return None

        # Edits must not silently queue another task.
        msg = update.get("message")
        if not isinstance(msg, dict):
            return None
        owner = self._owner(msg.get("chat"), msg.get("from"))
        if not owner:
            return None
        attachment = None
        doc = msg.get("document")
        photo = msg.get("photo")
        if isinstance(doc, dict):
            attachment = Attachment(doc.get("file_id"), doc.get("file_name", ""),
                                    doc.get("file_size"), doc.get("mime_type", ""))
        elif isinstance(photo, list) and photo and isinstance(photo[-1], dict):
            largest = photo[-1]
            attachment = Attachment(largest.get("file_id"), "photo.jpg",
                                    largest.get("file_size"), "image/jpeg")
        text = msg.get("caption" if attachment else "text", "")
        text = text.strip() if isinstance(text, str) else ""
        if text or attachment:
            self._last_chat_id = owner
            target = None
            if any(key in msg for key in ("reply_to_message", "external_reply", "reply_to_story", "quote")):
                # Only Bot API metadata names the target; never trust quoted text,
                # forwarded message IDs, or a message from a different conversation.
                target = 0
                quoted = msg.get("reply_to_message")
                if isinstance(quoted, dict) and "external_reply" not in msg and "reply_to_story" not in msg:
                    chat, mid = quoted.get("chat"), quoted.get("message_id")
                    if (isinstance(chat, dict) and chat.get("type") == "private"
                            and type(chat.get("id")) is int and chat["id"] == owner
                            and type(mid) is int and mid > 0):
                        target = mid
            return TelegramMessage(uid, owner, text, attachment, target)
        return None

    def poll_events(self) -> list[TelegramMessage | TelegramCallback]:
        try:
            updates = self._result("getUpdates", params={"offset": self.offset, "timeout": 0})
        except ArtifactError:
            print("[Telegram] Could not poll for updates.")
            return []
        events = []
        for update in updates if isinstance(updates, list) else []:
            if not isinstance(update, dict) or type(update.get("update_id")) is not int:
                continue
            self.offset = update["update_id"] + 1
            event = self._event(update)
            if event:
                events.append(event)
        return events

    def poll_all(self) -> tuple[list[tuple[str, int]], list[tuple[str, str]]]:
        """Legacy text-only polling interface. Jobs consume poll_events instead."""
        messages, callbacks = [], []
        for event in self.poll_events():
            if isinstance(event, TelegramCallback):
                callbacks.append((event.data, event.query_id))
            elif event.text and not event.attachment:
                messages.append((event.text, event.chat_id))
        return messages, callbacks

    def poll(self) -> list[tuple[str, int]]:
        return self.poll_all()[0]

    def download_input(self, message: TelegramMessage, workspace: Path) -> str:
        attachment = message.attachment
        if not self._allowed(message.chat_id) or not attachment:
            raise ArtifactError("No authorized attachment for this job.")
        check_input(attachment)
        result = self._result("getFile", params={"file_id": attachment.file_id})
        if not isinstance(result, dict):
            raise ArtifactError("Invalid Telegram file metadata.")
        size = result.get("file_size")
        check_size(size)
        if size is not None:
            if attachment.size is not None and size != attachment.size:
                raise ArtifactError("File size changed before download.")
            attachment = replace(attachment, size=size)
        path = result.get("file_path")
        # Only use the Bot API's own relative paths, never an attachment URL.
        if (not isinstance(path, str) or len(path) > 1024
                or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*(/[A-Za-z0-9_-][A-Za-z0-9_.-]*)*", path)):
            raise ArtifactError("Invalid Telegram file location.")
        try:
            with self.session.get(f"{self.file_base}/{path}", stream=True,
                                  allow_redirects=False, timeout=30) as response:
                if response.status_code != 200:
                    raise ArtifactError("Telegram download failed.")
                length = response.headers.get("Content-Length")
                if length is not None:
                    if not re.fullmatch(r"[0-9]{1,12}", length):
                        raise ArtifactError("Invalid download size.")
                    expected = int(length)
                    check_size(expected)
                    # iter_content returns decoded bytes, whereas a compressed
                    # Content-Length describes the wire representation.
                    if not response.headers.get("Content-Encoding"):
                        if attachment.size is not None and attachment.size != expected:
                            raise ArtifactError("File size changed before download.")
                        attachment = replace(attachment, size=expected)
                return save_input(workspace, attachment, response.iter_content(chunk_size=64 * 1024))
        except requests.RequestException:
            pass
        raise ArtifactError("Telegram download failed.")

    def send_output(self, chat_id: int, owner_chat_id: int, workspace: Path, name: str):
        if not self._allowed(chat_id) or owner_chat_id != chat_id or not self._allowed(owner_chat_id):
            raise ArtifactError("Only the job's owner can receive its output.")
        data = read_output(workspace, name)
        self._result("sendDocument", post=True, data={"chat_id": chat_id},
                     files={"document": (name, data, "application/octet-stream")}, timeout=30)

    def send_typing(self, chat_id: int):
        if self._allowed(chat_id):
            try:
                self._result("sendChatAction", post=True,
                             json={"chat_id": chat_id, "action": "typing"}, timeout=5)
            except ArtifactError:
                pass

    def start_typing_loop(self, chat_id: int, stop_event: threading.Event):
        while not stop_event.is_set():
            self.send_typing(chat_id)
            stop_event.wait(4)

    def send(self, chat_id: int, text: str) -> bool:
        if self._allowed(chat_id):
            try:
                self._result("sendMessage", post=True, json={"chat_id": chat_id, "text": text})
                return True
            except ArtifactError:
                print("[Telegram] Message was not confirmed.")
        return False

    def send_chunked(self, chat_id: int, text: str, max_len: int = 4000) -> bool:
        text = text.strip()
        chunks = message_chunks(text, max_len)
        for i, chunk in enumerate(chunks):
            if i:
                time.sleep(0.3)
            label = f"[{i+1}/{len(chunks)}] " if len(chunks) > 1 else ""
            if not self.send(chat_id, label + chunk):
                return False
        return bool(chunks)

    def send_inline_keyboard(self, chat_id: int, text: str, buttons: list[tuple[str, str]]) -> int:
        if not self._allowed(chat_id) or any(not 0 < len(d.encode("utf-8")) <= 64 for _, d in buttons):
            return 0
        keyboard = {
            "inline_keyboard": [[{"text": label, "callback_data": data}] for label, data in buttons]
        }
        try:
            result = self._result("sendMessage", post=True,
                                  json={"chat_id": chat_id, "text": text, "reply_markup": keyboard})
            mid = result.get("message_id") if isinstance(result, dict) else None
            return mid if type(mid) is int and mid > 0 else 0
        except ArtifactError:
            print("[Telegram] Keyboard was not confirmed.")
            return 0

    def answer_callback(self, callback_query_id: str, text: str = ""):
        payload = {"callback_query_id": callback_query_id}
        if text:
            payload["text"] = text[:200]
        try:
            self._result("answerCallbackQuery", post=True, json=payload, timeout=5)
        except ArtifactError:
            pass
