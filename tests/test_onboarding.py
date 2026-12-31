import unittest
from unittest.mock import Mock

from artifacts import ArtifactError
from examples.pair_telegram import discover, pairing_candidates

CODE = "/start openclawde-12345678"


def message(uid, owner=7, sender=7, chat_type="private", text=CODE, **rest):
    return {"update_id": uid, "message": {"chat": {"id": owner, "type": chat_type},
            "from": {"id": sender, "is_bot": False}, "text": text, **rest}}


class PairingTests(unittest.TestCase):
    def test_only_exact_private_nonforwarded_owner_message(self):
        updates = [message(1), message(2, owner=8, sender=7),
                   message(3, owner=8, sender=8, chat_type="group"),
                   message(4, owner=8, sender=8, text=CODE + " "),
                   message(5, owner=8, sender=8, forward_origin={"type": "user"}),
                   {"update_id": 6, "edited_message": message(6)["message"]},
                   message(7, owner=8, sender=8, via_bot={"id": 2})]
        self.assertEqual(pairing_candidates(updates, CODE), {7})

    def test_offset_acknowledges_match_not_subsequent_message(self):
        result = Mock(side_effect=[[message(3, text="old")], [message(4), message(5, text="new task")],
                                   [message(5, text="new task")]])
        self.assertEqual(discover(result, CODE), 7)
        self.assertEqual([c.kwargs["params"]["offset"] for c in result.call_args_list], [0, 4, 5])
        self.assertEqual(result.call_args_list[-1].kwargs["params"]["limit"], 1)

    def test_conflicting_candidates_refused(self):
        result = Mock(return_value=[message(1), message(2, owner=8, sender=8)])
        with self.assertRaisesRegex(ArtifactError, "More than one"):
            discover(result, CODE)
        self.assertEqual(result.call_count, 1)

    def test_timeout_does_not_guess(self):
        result = Mock(return_value=[])
        clock = Mock(side_effect=[0, 0, 121])
        self.assertIsNone(discover(result, CODE, clock=clock))


if __name__ == "__main__":
    unittest.main()
