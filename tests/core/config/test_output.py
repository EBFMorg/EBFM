# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This file was generated with the help of AI tools.

import unittest

from ebfm.core.config.output import select_output_fields

SMB = ["smb", "m w.e.", "sum", "Climatic mass balance"]
MELT = ["melt", "m w.e.", "sum", "Melt"]
SUB_T = ["subT", "K", "sample", "Temperature"]
CANDIDATES = [SMB, MELT, SUB_T]


class TestSelectOutputFields(unittest.TestCase):
    def test_selection(self):
        # name: (selected, skipped, expected)
        cases = {
            "neither given": (None, None, [SMB, MELT, SUB_T]),
            "selected": (["smb", "melt"], None, [SMB, MELT]),
            "selected in another order": (["subT", "smb"], None, [SMB, SUB_T]),
            "none selected": ([], None, []),
            "skipped": (None, ["melt"], [SMB, SUB_T]),
            "none skipped": (None, [], [SMB, MELT, SUB_T]),
            "all skipped": (None, ["smb", "melt", "subT"], []),
        }
        for name, (selected, skipped, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(select_output_fields(CANDIDATES, selected, skipped), expected)

    def test_rejected(self):
        # name: (selected, skipped)
        cases = {
            "both given": (["smb"], ["melt"]),
            "both given, empty": ([], []),
            "selected field not available": (["ebm_melt"], None),
            "skipped field not available": (None, ["ebm_melt"]),
        }
        for name, (selected, skipped) in cases.items():
            with self.subTest(name), self.assertRaises(AssertionError):
                select_output_fields(CANDIDATES, selected, skipped)


if __name__ == "__main__":
    unittest.main()
