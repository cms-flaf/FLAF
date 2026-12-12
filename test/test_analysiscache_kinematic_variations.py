#!/usr/bin/env python3
"""AnalysisCacheProducer.createAnalysisCache with variations taken from the file and computed in
the job, on the synthetic analysis of test_histtuple_kinematic_variations.py.

A payload producer computes y = 2 x + score from the variation's x and the variation's input
cache. Every configuration must give each output cache tree, row by row, the y of its variation;
a computed variation must read the caches made for it, not the central ones.

Needs ROOT and Corrections: run inside an analysis environment (source env.sh).
"""

import importlib
import os
import sys
import tempfile
import unittest
from unittest import mock

import pytest

pytestmark = pytest.mark.needs_root

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

import ROOT
import uproot

import FLAF.Analysis.AnalysisCacheProducer as AnalysisCacheProducer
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

    def run_cache(self, compute, record={"kinematic_corrections": {}}):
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
            histTupleDef=self.cache_def(),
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


if __name__ == "__main__":
    unittest.main()
