#!/usr/bin/env python3
"""Common/KinematicVariations.py: the `kinematic_variations` block of global.yaml. Plain Python,
no ROOT."""

import os
import sys
import unittest

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

from FLAF.Common.KinematicVariations import KinematicVariations  # noqa: E402

WEIGHTS = {
    "norm": {"pu": {"name": "CMS_pileup_{}"}},
    "shape": {
        "JER": {"name": "CMS_res_j_{}"},
        "JES_Total": {"name": "CMS_scale_j_{}"},
        "EleES": {"name": "CMS_scale_e_{}"},
    },
}


def make(cfg):
    params = {} if cfg is None else {"kinematic_variations": cfg}
    return KinematicVariations(params, WEIGHTS)


class Defaults(unittest.TestCase):
    def test_no_block_is_todays_behaviour(self):
        variations = make(None)
        self.assertEqual(variations.compute, [])
        self.assertIsNone(variations.stored_sources())
        self.assertFalse(variations.is_computed("JER"))
        self.assertIsNone(variations.interface)


class Store(unittest.TestCase):
    def test_consumed_minus_computed(self):
        variations = make({"compute": ["Central", "JER"], "store": "consumed"})
        self.assertEqual(variations.stored_sources(), ["Central", "JES_Total", "EleES"])
        self.assertTrue(variations.is_computed("Central"))
        self.assertTrue(variations.is_computed("JER"))
        self.assertFalse(variations.is_computed("EleES"))

    def test_consumed_keeps_central_when_everything_is_computed(self):
        variations = make(
            {"compute": ["Central", "JER", "JES_Total", "EleES"], "store": "consumed"}
        )
        self.assertEqual(variations.stored_sources(), ["Central"])

    def test_all(self):
        self.assertIsNone(make({"compute": ["JER"], "store": "all"}).stored_sources())


class Errors(unittest.TestCase):
    def test_unknown_key(self):
        with self.assertRaisesRegex(RuntimeError, "compute_all"):
            make({"compute_all": True})

    def test_source_not_consumed(self):
        with self.assertRaisesRegex(RuntimeError, "TauES_DM0"):
            make({"compute": ["TauES_DM0"]})

    def test_duplicate_source(self):
        with self.assertRaisesRegex(RuntimeError, "twice"):
            make({"compute": ["JER", "JER"]})

    def test_bad_store_mode(self):
        with self.assertRaisesRegex(RuntimeError, "store"):
            make({"store": "none"})

    def test_not_a_mapping(self):
        with self.assertRaisesRegex(RuntimeError, "mapping"):
            make(["JER"])


if __name__ == "__main__":
    unittest.main()
