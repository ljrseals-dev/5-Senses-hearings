import unittest
from senses_hearing import HearingMemory


class T(unittest.TestCase):
    def test_add_recall_forget(self):
        m = HearingMemory()
        self.assertTrue(m.add({"start": 0, "end": 1, "text": "open the north gate"}, "a"))
        self.assertEqual(m.recall("north gate")[0]["session"], "a")
        self.assertEqual(m.recall('" OR NOT *'), [])
        self.assertEqual(m.forget("a"), 1)
        self.assertEqual(m.recall("gate"), [])

    def test_rejects_bad_time(self):
        with self.assertRaises(ValueError):
            HearingMemory().add({"start": 2, "end": 1, "text": "x"}, "a")
