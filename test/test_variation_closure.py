#!/usr/bin/env python3
"""run_tools/check_variation_closure.py: the comparison of two histTuples by FullEventId.

Needs numpy, awkward and uproot: run inside an analysis environment (source env.sh).
"""

import os
import sys
import tempfile
import unittest

import pytest

pytestmark = pytest.mark.needs_root

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

import awkward as ak
import numpy as np
import uproot

from FLAF.Common.TupleHelpers import writeTree
from FLAF.run_tools.check_variation_closure import (
    compare_histtuples,
    compare_trees,
    computing_corrections,
)


def tree(ids, x, jets):
    return ak.Array(
        {
            "FullEventId": np.asarray(ids, dtype=np.uint64),
            "x": np.asarray(x, dtype=np.float32),
            "jet_pt": jets,
        }
    )


class Compare(unittest.TestCase):
    def test_same_events_other_order(self):
        a = tree([1, 2, 3], [1.0, 2.0, 3.0], [[10.0], [], [30.0, 31.0]])
        b = tree([3, 1, 2], [3.0, 1.0, 2.0], [[30.0, 31.0], [10.0], []])
        result = compare_trees(a, b, rtol=1e-6, atol=0)
        self.assertEqual(
            (result["only_a"], result["only_b"], result["columns"]), (0, 0, {})
        )

    def test_rounding_within_tolerance(self):
        a = tree([1, 2], [100.0, 200.0], [[10.0], [20.0]])
        b = tree([1, 2], [100.2, 200.0], [[10.01], [20.0]])
        self.assertEqual(compare_trees(a, b, rtol=1e-2, atol=0)["columns"], {})

    def test_differences(self):
        a = tree([1, 2, 3], [1.0, 2.0, 3.0], [[10.0], [20.0], [30.0]])
        b = tree([1, 2, 4], [1.0, 2.5, 4.0], [[10.0], [20.0, 21.0], [40.0]])
        result = compare_trees(a, b, rtol=1e-3, atol=0)
        self.assertEqual((result["only_a"], result["only_b"]), (1, 1))
        self.assertEqual(result["columns"]["x"]["n_differ"], 1)
        self.assertEqual(result["columns"]["jet_pt"]["n_differ"], 1)

    def test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for n, x in enumerate([[1.0, 2.0], [1.0, 5.0]]):
                path = os.path.join(tmp, f"h{n}.root")
                with uproot.recreate(path) as f:
                    for name in ["Events", "Events__JES__Up"]:
                        writeTree(
                            f,
                            name,
                            {
                                "FullEventId": np.array([1, 2], dtype=np.uint64),
                                "x": np.array(x, dtype=np.float32),
                            },
                        )
                files.append(path)
            report, passed = compare_histtuples(files[0], files[0], 1e-2, 0, 0)
            self.assertTrue(passed)
            report, passed = compare_histtuples(files[0], files[1], 1e-2, 0, 0)
            self.assertFalse(passed)
            self.assertEqual(report["Events__JES__Up"]["columns"]["x"]["n_differ"], 1)
            # One differing event in two is within a 50 % allowance.
            self.assertTrue(compare_histtuples(files[0], files[1], 1e-2, 0, 0.5)[1])
            # A file without trees (e.g. an RNTuple) is refused, not passed.
            empty = os.path.join(tmp, "empty.root")
            with uproot.recreate(empty) as f:
                f["Events"] = {"x": np.array([1.0])}
            with self.assertRaisesRegex(RuntimeError, "no TTree"):
                compare_histtuples(empty, empty, 1e-2, 0, 0)


class Stages(unittest.TestCase):
    # The computing run of the closure check passes the stage check, also for an analysis that
    # computes nothing in its own configuration.
    def test_computing_run(self):
        from FLAF.Common.KinematicVariations import (
            KinematicVariations,
            check_kinematic_corrections,
        )

        corrections = {
            "JER": {"stages": ["AnaTuple", "HistTuple"], "apply_jet_horns_fix": True},
            "JEC": {"stage": "AnaTuple"},
            "btag": {"stages": ["AnaTuple", "HistTuple"]},
        }
        written = computing_corrections(corrections)
        variations = KinematicVariations(
            {"kinematic_variations": {"compute": ["JER"]}}, {"shape": {"JER": {}}}
        )
        for stage in ["AnalysisCache", "HistTuple"]:
            check_kinematic_corrections(variations, {"corrections": written}, stage)
        self.assertEqual(written["btag"], corrections["btag"])
        self.assertTrue(written["JER"]["apply_jet_horns_fix"])
        self.assertEqual(
            written["JEC"]["stages"], ["AnaTuple", "AnalysisCache", "HistTuple"]
        )
        self.assertEqual(corrections["JEC"], {"stage": "AnaTuple"})


if __name__ == "__main__":
    unittest.main()
