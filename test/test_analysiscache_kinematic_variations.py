#!/usr/bin/env python3
"""AnalysisCacheProducer.createAnalysisCache with variations taken from the file and computed in
the job, on the synthetic analysis of test_histtuple_kinematic_variations.py.

A payload producer computes y = 2 x + score from the variation's x and the variation's input
cache. Every configuration must give each output cache tree, row by row, the y of its variation;
a computed variation must read the caches made for it, not the central ones. With a selection in
GetDfw, every output still has one row per anaTuple event (NaN where the variation's selection
fails), since a cache is matched to its anaTuple by row.

Needs ROOT and Corrections: run inside an analysis environment (source env.sh).
"""

import importlib
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pytest

pytestmark = pytest.mark.needs_root

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

import ROOT
import uproot

import FLAF.Analysis.AnalysisCacheProducer as AnalysisCacheProducer
from FLAF.Analysis.AnalysisCacheProducer import UNFILLED_EVENT_ID
import FLAF.Common.Utilities as Utilities
from test_histtuple_kinematic_variations import (
    CACHE_OFFSET,
    INTERFACE,
    N,
    RECORD_NAME,
    SHIFT,
    TREES,
    histtuple_def,
    make_setup,
    write_inputs,
)

PRODUCER = """
class Payload:
    def __init__(self, config, name, era):
        self.payload_name = name

    def run(self, dfw):
        dfw.df = dfw.df.Define(f"{self.payload_name}_y", "2 * x + score")
        dfw.colToSave.append(f"{self.payload_name}_y")
        return dfw
"""


class CreateAnalysisCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        with open(os.path.join(self.tmp.name, "interface.py"), "w") as f:
            f.write(INTERFACE)
        with open(os.path.join(self.tmp.name, "kv_test_payload.py"), "w") as f:
            f.write(PRODUCER)
        sys.path.insert(0, self.tmp.name)
        sys.modules.pop("kv_test_payload", None)
        importlib.invalidate_caches()
        self.env = mock.patch.dict(os.environ, {"ANALYSIS_PATH": self.tmp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        sys.path.remove(self.tmp.name)
        sys.modules.pop("kv_test_payload", None)
        self.tmp.cleanup()

    @staticmethod
    def cache_def():
        # A payload cache stores the payload columns only.
        definition = histtuple_def()
        definition.GetDfw = lambda df, *args, **kwargs: Utilities.DataFrameWrapper(
            df, []
        )
        return definition

    @staticmethod
    def selecting_cache_def():
        # The analysis selection, on the variation's x: rows 10-15 (Central), 9-15 (Up), 10-16 (Down).
        definition = histtuple_def()
        definition.GetDfw = lambda df, *args, **kwargs: Utilities.DataFrameWrapper(
            df.Filter("x > 9.25 && x < 15.6"), []
        )
        return definition

    def run_cache(self, compute, record={"kinematic_corrections": {}}, definition=None):
        anatuple, cache = write_inputs(self.tmp.name, record)
        setup = make_setup(compute)
        setup.global_params["payload_producers"] = {
            "pl": {
                "producers_module_name": "kv_test_payload",
                "producer_name": "Payload",
                "columns": ["y"],
            }
        }
        options = ROOT.RDF.RSnapshotOptions()
        options.fMode = "RECREATE"
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir, exist_ok=True)
        files = AnalysisCacheProducer.createAnalysisCache(
            setup=setup,
            dataset_name="TT_ds",
            inFileName=anatuple,
            era="Run3_2022EE",
            cacheFileNames={"dnn": cache},
            snapshotOptions=options,
            producer_to_run="pl",
            uprootCompression=uproot.ZLIB(1),
            workingDir=out_dir,
            histTupleDef=definition or self.cache_def(),
        )
        result = {}
        for file_name in files:
            with uproot.open(file_name) as f:
                for key in f.keys(cycle=False):
                    result[key] = f[key].arrays(["FullEventId", "pl_y"], library="np")
        return result

    def check_outputs(self, result):
        self.assertEqual(sorted(result), sorted(TREES.values()))
        for (source, scale), tree in TREES.items():
            with self.subTest(tree=tree):
                arrays = result[tree]
                self.assertEqual(list(arrays["FullEventId"]), list(range(N)))
                self.assertEqual(
                    list(arrays["pl_y"]),
                    [2 * (i + SHIFT[scale]) + i + CACHE_OFFSET[tree] for i in range(N)],
                )

    def check_selected_outputs(self, result):
        self.assertEqual(sorted(result), sorted(TREES.values()))
        for (source, scale), tree in TREES.items():
            with self.subTest(tree=tree):
                arrays = result[tree]
                self.assertEqual(len(arrays["FullEventId"]), N)
                for i, (event_id, y) in enumerate(
                    zip(arrays["FullEventId"], arrays["pl_y"])
                ):
                    x = i + SHIFT[scale]
                    if 9.25 < x < 15.6:
                        self.assertEqual(event_id, i)
                        self.assertEqual(y, 2 * x + i + CACHE_OFFSET[tree])
                    else:
                        self.assertEqual(event_id, UNFILLED_EVENT_ID)
                        self.assertTrue(np.isnan(y))

    def test_selection_keeps_every_row(self):
        for compute, record in [
            (None, {"kinematic_corrections": {}}),
            (["JES"], {"kinematic_corrections": {}}),
            (["Central", "JES"], None),
        ]:
            with self.subTest(compute=compute):
                self.check_selected_outputs(
                    self.run_cache(compute, record, self.selecting_cache_def())
                )

    def test_without_block(self):
        self.check_outputs(self.run_cache(None))

    def test_jes_computed(self):
        self.check_outputs(self.run_cache(["JES"]))

    def test_central_computed(self):
        self.check_outputs(self.run_cache(["Central"]))

    def test_everything_computed(self):
        self.check_outputs(self.run_cache(["Central", "JES"], record=None))

    def test_mixed_without_record_raises(self):
        with self.assertRaisesRegex(RuntimeError, RECORD_NAME):
            self.run_cache(["JES"], record=None)


class AlignToInputRows(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.file = os.path.join(self.tmp.name, "cache.root")

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, data, compression=uproot.LZMA(9)):
        from FLAF.Common.TupleHelpers import writeTree

        with uproot.recreate(self.file, compression=compression) as f:
            writeTree(f, "Events", data)

    def align(self, input_ids, rows):
        from FLAF.Common.TupleHelpers import writeTree

        input_file = os.path.join(self.tmp.name, "anaTuple.root")
        with uproot.recreate(input_file) as f:
            writeTree(
                f, "Events", {"FullEventId": np.asarray(input_ids, dtype=np.uint64)}
            )
        AnalysisCacheProducer.align_to_input_rows(
            self.file,
            "Events",
            input_file,
            "Events",
            np.asarray(rows, dtype=np.int64),
            uproot.LZMA(9),
        )
        with uproot.open(self.file) as f:
            return f["Events"].arrays(library="np")

    def test_rows_in_input_order_with_fills(self):
        self.write(
            {
                "FullEventId": np.array([9, 5], dtype=np.uint64),
                "pl_f": np.array([1.5, 2.5], dtype=np.float32),
                "pl_i": np.array([7, 8], dtype=np.int32),
                "pl_b": np.array([True, True]),
            }
        )
        out = self.align([5, 3, 9, 1], rows=[2, 0])
        u = UNFILLED_EVENT_ID
        self.assertEqual(list(out["FullEventId"]), [5, u, 9, u])
        self.assertEqual(out["pl_f"][0], 2.5)
        self.assertEqual(out["pl_f"][2], 1.5)
        self.assertTrue(np.isnan(out["pl_f"][[1, 3]]).all())
        self.assertEqual(list(out["pl_i"]), [8, -1, 7, -1])
        self.assertEqual(list(out["pl_b"]), [True, False, True, False])
        self.assertEqual(out["pl_f"].dtype, np.float32)
        # The rewritten cache keeps the maximal compression (LZMA level 9).
        root_file = ROOT.TFile.Open(self.file)
        self.assertEqual(root_file.GetCompressionSettings(), 209)
        root_file.Close()

    def test_repeated_input_event_id_placed_by_row(self):
        # Two input files whose names collide in FullEventId: only the second row was selected.
        self.write(
            {
                "FullEventId": np.array([10], dtype=np.uint64),
                "pl_f": np.array([4.0], dtype=np.float32),
            }
        )
        out = self.align([10, 7, 10, 3], rows=[2])
        self.assertEqual(
            list(out["FullEventId"]), [UNFILLED_EVENT_ID] * 2 + [10, UNFILLED_EVENT_ID]
        )
        self.assertEqual(out["pl_f"][2], 4.0)
        self.assertTrue(np.isnan(out["pl_f"][0]))

    def test_inconsistent_rows_refused(self):
        for ids, rows in [([5], [1]), ([5, 5], [0, 0]), ([5], [7]), ([5, 3], [0])]:
            with self.subTest(ids=ids, rows=rows):
                self.write(
                    {
                        "FullEventId": np.array(ids, dtype=np.uint64),
                        "pl_f": np.zeros(len(ids), dtype=np.float32),
                    }
                )
                with self.assertRaisesRegex(
                    RuntimeError, "do not match the input rows"
                ):
                    self.align([5, 3, 9], rows)

    def test_jagged_column_refused(self):
        import awkward as ak

        self.write(
            {
                "FullEventId": np.array([5], dtype=np.uint64),
                "pl_v": ak.Array([[1.0, 2.0]]),
            }
        )
        with self.assertRaisesRegex(RuntimeError, "cannot be aligned"):
            self.align([5, 3], rows=[0])

    def test_aligned_cache_is_not_rewritten(self):
        self.write(
            {
                "FullEventId": np.array([5, 3], dtype=np.uint64),
                "pl_f": np.zeros(2, dtype=np.float32),
            },
            compression=uproot.ZLIB(1),
        )
        self.align([5, 3], rows=[0, 1])
        root_file = ROOT.TFile.Open(self.file)
        self.assertEqual(root_file.GetCompressionSettings(), 101)
        root_file.Close()


if __name__ == "__main__":
    unittest.main()
