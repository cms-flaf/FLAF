#!/usr/bin/env python3
"""CreateDataFrame for variations computed from the central tree.

- cacheTreeName attaches the caches made for a variation to the tree it is computed from.
- variationCaches attaches the caches of several variations to one tree; ExposeVariationCaches
  gives each variation's branch of the dataframe its own cache values under the plain names.
- A cache with another number of rows than its tree is refused.

Needs ROOT: run inside an analysis environment (source env.sh).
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

import ROOT

from FLAF.Common.Utilities import CreateDataFrame, ExposeVariationCaches

ROOT.gROOT.SetBatch(True)
ROOT.gROOT.ProcessLine(f".include {flaf_repo}")
ROOT.gInterpreter.Declare('#include "include/Utilities.h"')

N = 50
# The cache of each variation: a value that tells the variation apart, and an array.
VARIATIONS = {"Events": 0, "Events__JES__Up": 1, "Events__JES__Down": 2}


def snapshot(df, tree, path, columns, update):
    options = ROOT.RDF.RSnapshotOptions()
    options.fMode = "UPDATE" if update else "RECREATE"
    df.Snapshot(tree, path, columns, options)


class VariationCaches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.anatuple = os.path.join(cls.tmp.name, "anaTuple.root")
        cls.cache = os.path.join(cls.tmp.name, "cache.root")
        cls.short_cache = os.path.join(cls.tmp.name, "short_cache.root")
        base = ROOT.RDataFrame(N).Define(
            "FullEventId", "static_cast<ULong64_t>(rdfentry_)"
        )
        base = base.Define("valid", "true").Define("x", "static_cast<float>(rdfentry_)")
        snapshot(base, "Events", cls.anatuple, ["FullEventId", "valid", "x"], False)
        for n, (tree, k) in enumerate(VARIATIONS.items()):
            df = ROOT.RDataFrame(N).Define(
                "score", f"static_cast<float>(rdfentry_ * 10 + {k})"
            )
            df = df.Define("score_arr", f"ROOT::RVecF(rdfentry_ % 3, {k}.f)")
            # A cache carries its own FullEventId; the anaTuple's must stay.
            df = df.Define("FullEventId", "static_cast<ULong64_t>(rdfentry_ + 1000)")
            snapshot(df, tree, cls.cache, ["FullEventId", "score", "score_arr"], n > 0)
        df = ROOT.RDataFrame(N - 1).Define("score", "1.f")
        snapshot(df, "Events", cls.short_cache, ["score"], False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def bad_rows(self, df, k):
        df = df.Define(
            "bad",
            f"score != static_cast<float>(rdfentry_ * 10 + {k}) || Any(score_arr != {k}.f)"
            " || score_arr.size() != rdfentry_ % 3 || FullEventId != rdfentry_",
        )
        return df.Sum("bad")

    def test_cache_tree_name(self):
        files = {}
        _, df, _, _ = CreateDataFrame(
            treeName="Events",
            fileName=self.anatuple,
            caches={"dnn": self.cache},
            files=files,
            cacheTreeName="Events__JES__Up",
        )
        self.assertEqual(self.bad_rows(df, 1).GetValue(), 0)

    def test_variation_caches_in_one_event_loop(self):
        files = {}
        variation_trees = {
            ("Central", "Central"): "Events",
            ("JES", "Up"): "Events__JES__Up",
            ("JES", "Down"): "Events__JES__Down",
        }
        _, df, _, _ = CreateDataFrame(
            treeName="Events",
            fileName=self.anatuple,
            caches={"dnn": self.cache},
            files=files,
            variationCaches=variation_trees,
        )
        results = []
        for (source, scale), tree in variation_trees.items():
            branch = ExposeVariationCaches(df, ["dnn"], source, scale)
            results.append(self.bad_rows(branch, VARIATIONS[tree]))
        ROOT.RDF.RunGraphs(results)
        self.assertEqual([r.GetValue() for r in results], [0, 0, 0])

    def test_unknown_variation_raises(self):
        files = {}
        _, df, _, _ = CreateDataFrame(
            treeName="Events",
            fileName=self.anatuple,
            caches={"dnn": self.cache},
            files=files,
            variationCaches={("JES", "Up"): "Events__JES__Up"},
        )
        with self.assertRaisesRegex(RuntimeError, "JER"):
            ExposeVariationCaches(df, ["dnn"], "JER", "Up")

    def test_cache_with_other_row_count_raises(self):
        with self.assertRaisesRegex(RuntimeError, "row number"):
            CreateDataFrame(
                treeName="Events",
                fileName=self.anatuple,
                caches={"dnn": self.short_cache},
                files={},
            )


if __name__ == "__main__":
    unittest.main()
