# SPDX-FileCopyrightText: 2026 EBFM Authors
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Content partially generated with the assistance of AI tools.
# Claude Code: Opus 5.5

"""The invariants validate_grid checks on a grid."""

import unittest

import numpy as np

from ebfm.core.grid import PER_COLUMN_FIELDS, validate_grid


def _make_grid(mask: np.ndarray) -> dict:
    """A grid with one column per mask entry, valid in everything but possibly the mask."""
    grid = {field: np.zeros(len(mask)) for field in PER_COLUMN_FIELDS}
    grid["column_id"] = np.arange(len(mask))
    grid["mask"] = mask
    return grid


class TestValidateGridMask(unittest.TestCase):
    def test_boolean_mask_is_accepted(self):
        validate_grid(_make_grid(np.array([True, False, True])))

    def test_non_boolean_mask_is_rejected(self):
        cases = {
            "integer": np.array([1, 0, 1]),
            "float": np.array([1.0, 0.0, 1.0]),
        }
        for name, mask in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(AssertionError, "must be boolean"):
                    validate_grid(_make_grid(mask))


if __name__ == "__main__":
    unittest.main()
