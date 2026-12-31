"""Offline Bot API boundary and filesystem tests; no Telegram account needed."""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

from artifacts import MAX_FILE_BYTES, Attachment, ArtifactError, list_outputs, read_output, save_input
from telegram import TelegramCallback, TelegramHandler, TelegramMessage


def response(result=None, *, chunks=(), status=200, ok=True, headers=None):
    reply = MagicMock()
    reply.__enter__.return_value = reply
    reply.status_code = status
    reply.headers = headers or {}
    reply.json.return_value = {"ok": ok, "result": result}
    reply.iter_content.return_value = iter(chunks)
    return reply


def message(uid, owner=12, sender=12, kind="private", **payload):
    return {"update_id": uid, "message": {"chat": {"type": kind, "id": owner},
                                          "from": {"id": sender}, **payload}}


def callback(uid, owner=12, sender=12, kind="private", **payload):
    return {"update_id": uid, "callback_query": {
        "message": {"chat": {"type": kind, "id": owner}}, "from": {"id": sender},
        "id": "query", "data": "approve:job", **payload}}


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.work = self.root / "job_1"
        self.work.mkdir()
        self.doc = Attachment("mock-file-id", "input.csv", 4, "text/csv")

    def bot(self, ids=(12,)):
        self.session = MagicMock()
        self.session.get.return_value = response({})
        with patch("telegram.requests.Session", return_value=self.session):
            bot = TelegramHandler("mock-secret", list(ids))
        self.session.reset_mock()
        return bot

    def test_bot_identity_requires_confirmed_getme(self):
        session = MagicMock()
        with patch("telegram.requests.Session", return_value=session), contextlib.redirect_stdout(io.StringIO()):
            for payload in ({"id": 124, "is_bot": True}, {"id": 123, "is_bot": False}, {}, None):
                session.get.return_value = response(payload)
                self.assertIsNone(TelegramHandler("123:fixture", [12]).bot_id)
            session.get.return_value = response(ok=False)
            self.assertIsNone(TelegramHandler("123:fixture", [12]).bot_id)
            session.get.return_value = response({"id": 123, "is_bot": True})
            self.assertEqual(TelegramHandler("123:fixture", [12]).bot_id, "123")

    def test_ordered_private_allowlisted_events_and_offsets(self):
        bot = self.bot()
        doc = {"file_id": "mock-file-id", "file_name": "input.csv",
               "file_size": 4, "mime_type": "text/csv"}
        updates = [
            message(1, text=" Hello "),
            callback(2, sender=31), callback(3, inline_message_id="inline"),
            message(4, owner=31, sender=31, text="Other owner"),
            message(5, owner=12, sender=11, text="Spoof"),
            message(6, kind="group", text="Group"),
            message(7, document=doc, caption=" sort "),
            callback(8),
            message(9, photo=[{"file_id": "small"}, {"file_id": "large", "file_size": 9}]),
            callback(10, kind="channel"),
            {"update_id": 11, "edited_message": message(11, text="Edited")["message"]},
            callback(12, message=None), callback(13, data="x" * 65),
        ]
        self.session.get.return_value = response(updates)
        self.assertEqual(bot.poll_events(), [
            TelegramMessage(1, 12, "Hello"), TelegramMessage(7, 12, "sort", self.doc),
            TelegramCallback(8, 12, "approve:job", "query"),
            TelegramMessage(9, 12, "", Attachment("large", "photo.jpg", 9, "image/jpeg")),
        ])
        self.assertEqual(bot.offset, 14)

    def test_reply_uses_only_local_private_message_metadata(self):
        bot = self.bot()
        source = {"chat": {"id": 12, "type": "private"}, "message_id": 42,
                  "text": "untrusted text /new another task"}
        direct = bot._event(message(1, text="new instruction", reply_to_message=source))
        self.assertEqual(direct, TelegramMessage(1, 12, "new instruction", reply_to_message_id=42))
        for payload in ({"reply_to_message": {**source, "message_id": True}},
                        {"reply_to_message": {**source, "chat": {"id": 13, "type": "private"}}},
                        {"reply_to_message": None}, {"reply_to_story": {"id": 42}},
                        {"quote": {"text": "a job id"}}, {"external_reply": {"message_id": 42}}):
            self.assertEqual(bot._event(message(2, text="reply", **payload)).reply_to_message_id, 0)
        self.assertIsNone(bot._event(message(3, text="independent")).reply_to_message_id)
        self.assertIsNone(bot._event(message(4, sender=13, text="reply", reply_to_message=source)))

    def test_keyboard_delivery_requires_an_actual_message_id(self):
        bot = self.bot()
        for value in (True, "42", None, -1, 0):
            self.session.post.return_value = response({"message_id": value})
            self.assertEqual(bot.send_inline_keyboard(12, "status", [("View", "job:id")]), 0)

    def test_empty_allowlist_and_recipient_guard(self):
        bot = self.bot(())
        self.session.get.return_value = response([message(1, text="Hello"), callback(2)])
        self.assertEqual(bot.poll_events(), [])
        self.assertFalse(bot.send(12, "private"))
        self.assertEqual(bot.send_inline_keyboard(12, "approve?", [("ok", "a")]), 0)
        with self.assertRaises(ArtifactError):
            bot.download_input(TelegramMessage(1, 12, "", self.doc), self.work)
        with self.assertRaises(ArtifactError):
            bot.send_output(12, 12, self.work, "out.txt")
        self.session.post.assert_not_called()

    def test_streamed_download_and_duplicate(self):
        bot = self.bot()
        self.session.get.side_effect = [response({"file_path": "documents/file_1.csv", "file_size": 4}),
                                       response(chunks=[b"ab", b"cd"], headers={"Content-Length": "4"})]
        self.assertEqual(bot.download_input(TelegramMessage(1, 12, "", self.doc), self.work), "input.csv")
        self.assertEqual((self.work / "inputs" / "input.csv").read_bytes(), b"abcd")
        self.assertFalse(self.session.get.call_args.kwargs["allow_redirects"])
        with self.assertRaises(ArtifactError):
            save_input(self.work, self.doc, [b"EFGH"])
        self.assertEqual([p.name for p in (self.work / "inputs").iterdir()], ["input.csv"])
        self.assertEqual((self.work / "inputs" / "input.csv").read_bytes(), b"abcd")

    def test_filename_escapes_and_unsupported_types_never_fetch(self):
        bot = self.bot()
        for name in ["/x.txt", "../x.txt", "a/b.txt", "a\\b.txt", "C:x.txt", ".hidden.txt",
                     "bad\n.txt", "dir\u202e.txt", "no_extension", "danger.py", "云" * 61 + ".txt"]:
            with self.subTest(name=name), self.assertRaises(ArtifactError):
                doc = Attachment("id", name, 2, "text/plain")
                bot.download_input(TelegramMessage(1, 12, "", doc), self.work)
        self.session.get.assert_not_called()

    def test_getfile_paths_do_not_authorize_other_urls(self):
        bot = self.bot()
        for path in ["https://other.example/file", "//other.example/file", "../file", "a/../file",
                     "a%2f..%2ffile", "a?token=q", "a\\b", "a#frag"]:
            with self.subTest(path=path), self.assertRaises(ArtifactError):
                self.session.get.return_value = response({"file_path": path})
                bot.download_input(TelegramMessage(1, 12, "", self.doc), self.work)
        self.assertTrue(all(call.args[0].endswith("/getFile")
                            for call in self.session.get.call_args_list))

    def test_preflight_stream_limit_incomplete_and_cleanup(self):
        bot = self.bot()
        with self.assertRaises(ArtifactError):
            huge = Attachment("id", "big.pdf", MAX_FILE_BYTES + 1, "application/pdf")
            bot.download_input(TelegramMessage(1, 12, "", huge), self.work)
        self.session.get.assert_not_called()
        for chunks in [[b"abc"], [b"a" * MAX_FILE_BYTES, b"x"]]:
            with self.subTest(), self.assertRaises(ArtifactError):
                save_input(self.work, self.doc, chunks)
        self.assertEqual(list((self.work / "inputs").iterdir()), [])
        self.session.get.side_effect = [
            response({"file_path": "file.png"}), response(headers={"Content-Length": str(MAX_FILE_BYTES + 1)}),
        ]
        with self.assertRaises(ArtifactError):
            bot.download_input(TelegramMessage(1, 12, "", self.doc), self.work)

    def test_separate_workspaces_and_verified_recipient(self):
        bot = self.bot((12, 31))
        work2 = self.root / "job_2"
        work2.mkdir()
        for work, data in ((self.work, b"first"), (work2, b"second")):
            (work / "outputs").mkdir()
            (work / "outputs" / "report.md").write_bytes(data)
        self.session.post.return_value = response({})
        # The controller maps job ID to workspace; the transport must open only
        # the supplied workspace, even if a sibling uses the identical filename.
        for work, owner, expected in ((self.work, 12, b"first"), (work2, 12, b"second"),
                                      (work2, 31, b"second")):
            bot.send_output(owner, owner, work, "report.md")
            kw = self.session.post.call_args.kwargs
            self.assertEqual(kw["data"], {"chat_id": owner})
            self.assertEqual(kw["files"]["document"][1], expected)
        self.session.post.reset_mock()
        with self.assertRaises(ArtifactError):
            bot.send_output(12, 31, self.work, "report.md")
        with self.assertRaises(ArtifactError):
            bot.send_output(12, 12, self.work, "../job_2/outputs/report.md")
        self.session.post.assert_not_called()

    def test_symlinks_hardlinks_and_fifo_are_not_delivered(self):
        outside = self.root / "private.txt"
        outside.write_bytes(b"never send")
        outputs = self.work / "outputs"
        outputs.mkdir()
        (outputs / "symlink.txt").symlink_to(outside)
        os.link(outside, outputs / "hardlink.txt")
        os.mkfifo(outputs / "pipe.txt")
        for name in ["symlink.txt", "hardlink.txt", "pipe.txt"]:
            with self.subTest(name=name), self.assertRaises(ArtifactError):
                read_output(self.work, name)
        (self.work / "inputs").symlink_to(self.root)
        with self.assertRaises(ArtifactError):
            save_input(self.work, self.doc, [b"1234"])
        self.assertFalse((self.root / self.doc.name).exists())
        old = self.work / "real_outputs"
        outputs.rename(old)
        outputs.symlink_to(self.root)
        with self.assertRaises(ArtifactError):
            read_output(self.work, "private.txt")
        (self.root / "alias").symlink_to(self.work)
        with self.assertRaises(ArtifactError):
            read_output(self.root / "alias", "private.txt")

    def test_symlinked_job_ancestor_does_not_switch_workspaces(self):
        other = self.root / "real"
        outputs = other / "workspace" / "outputs"
        outputs.mkdir(parents=True)
        (outputs / "report.txt").write_text("not this job's output")
        fake_job = self.root / "swapped_job"
        fake_job.symlink_to(other)
        with self.assertRaises(ArtifactError):
            read_output(fake_job / "workspace", "report.txt")

    def test_output_listing_uses_same_rules_and_keeps_a_bounded_sorted_index(self):
        self.assertEqual(list_outputs(self.work), [])
        outputs = self.work / "outputs"
        outputs.mkdir()
        for i in reversed(range(70)):
            (outputs / f"{i:02}.json").write_text("{}")
        (outputs / "00.txt").symlink_to(outputs / "01.json")
        (outputs / ".hidden.csv").touch()
        (outputs / "00.sh").touch()
        (outputs / "00.pdf").mkdir()
        self.assertEqual(list_outputs(self.work), [f"{i:02}.json" for i in range(64)])
        with self.assertRaises(ArtifactError):
            read_output(self.work, "00.sh")

    def test_download_destination_symlink_is_not_replaced(self):
        dest = self.work / "inputs"
        dest.mkdir()
        external = self.root / "private.txt"
        external.write_text("untouched")
        (dest / self.doc.name).symlink_to(external)
        with self.assertRaises(ArtifactError):
            save_input(self.work, self.doc, [b"1234"])
        self.assertEqual(external.read_text(), "untouched")

    def test_download_failure_surfaces_no_request_url_or_partial_file(self):
        bot = self.bot()
        def interrupted():
            yield b"ab"
            raise requests.ConnectionError("https://example.org/mock-secret")
        self.session.get.side_effect = [
            response({"file_path": "documents/input.csv"}), response(chunks=interrupted())]
        with self.assertRaises(ArtifactError) as error:
            bot.download_input(TelegramMessage(1, 12, "", self.doc), self.work)
        self.assertNotIn("mock-secret", str(error.exception))
        self.assertEqual(list((self.work / "inputs").iterdir()), [])

    def test_never_return_secrets_or_claim_failed_sends(self):
        bot = self.bot()
        self.session.post.side_effect = requests.ConnectionError("https://example.org/mock-secret")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(bot.send_chunked(12, "hello"))
        self.assertNotIn("mock-secret", buf.getvalue())
        self.session.post.side_effect = None
        self.session.post.return_value = response(ok=False)
        self.assertFalse(bot.send(12, "hello"))
        self.assertEqual(bot.send_inline_keyboard(12, "approve?", [("ok", "a" * 65)]), 0)
        self.session.post.return_value = response({"message_id": 42})
        self.assertEqual(bot.send_inline_keyboard(12, "approve?", [("ok", "a" * 64)]), 42)
        self.assertTrue(bot.send_chunked(12, "hello"))


if __name__ == "__main__":
    unittest.main()
