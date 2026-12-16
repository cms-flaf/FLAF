#!/usr/bin/env python3
"""HistTupleProducer.createHistTuple with variations taken from the file and computed in the job.

A synthetic analysis: an anaTuple with a central tree and the stored JES trees (x as a delta to the
central tree, as the fuse step stores it), a cache per
variation, and a variation interface that shifts x by +-0.5 from the central tree. Every
configuration must give each output tree the x of its variation and the cache of its variation:
- no kinematic_variations block (today's path, every variation read from the file);
- JES computed, Central from the file (one event loop for the computed ones);
- Central computed, JES from the file (the shifted trees read their deltas against the file's
  central tree);
- everything computed.
A job that mixes computed and stored variations refuses a file without the variation_config
record, and one whose record differs from its own corrections.
For data with a computed Central, the bad-MET filter waived at production is applied here: in its
runs the recomputed flag replaces NanoAOD's, elsewhere NanoAOD's flag cuts.

Needs ROOT and Corrections: run inside an analysis environment (source env.sh).
"""

import os
import sys
import tempfile
import types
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

import FLAF.Analysis.HistTupleProducer as HistTupleProducer
import FLAF.Common.Utilities as Utilities
from FLAF.Common.KinematicVariations import RECORD_NAME, record_json
from FLAF.Common.Setup import ERA_IDS

ROOT.gROOT.SetBatch(True)
ROOT.gROOT.ProcessLine(f".include {flaf_repo}")
ROOT.gInterpreter.Declare('#include "include/Utilities.h"')
ROOT.gInterpreter.Declare('#include "include/AnalysisTools.h"')

ERA = "Run3_2022EE"
N = 20
SHIFT = {"Central": 0.0, "Up": 0.5, "Down": -0.5}
CACHE_OFFSET = {"Events": 0, "Events__JES__Up": 1000, "Events__JES__Down": 2000}
TREES = {
    ("Central", "Central"): "Events",
    ("JES", "Up"): "Events__JES__Up",
    ("JES", "Down"): "Events__JES__Down",
}

INTERFACE = """
def prepare(df, *, corrections, setup, isData):
    return df.Define("x_shift", "0.5f")


def apply(df, source, scale, *, computed, corrections, setup, isData):
    if not computed:
        return df
    sign = {"Up": 1, "Down": -1}.get(scale, 0)
    return df.Redefine("x", f"x + {sign} * x_shift")


def input_columns(*, corrections, setup, isData):
    return ["x"]
"""


def histtuple_def():
    def GetDfw(df, setup, dataset_name, corrections=None, stage=None):
        return Utilities.DataFrameWrapper(df, ["FullEventId", "x", "score"])

    def DefineWeightForHistograms(*, dfw, final_weight_name, **kwargs):
        dfw.df = dfw.df.Define(final_weight_name, "1.f")

    return types.SimpleNamespace(
        Initialize=lambda: None,
        analysis_setup=lambda setup: None,
        GetDfw=GetDfw,
        DefineWeightForHistograms=DefineWeightForHistograms,
    )


def write_inputs(directory, record):
    anatuple = os.path.join(directory, "anaTuple.root")
    cache = os.path.join(directory, "cache.root")
    for n, ((source, scale), tree) in enumerate(TREES.items()):
        options = ROOT.RDF.RSnapshotOptions()
        options.fMode = "UPDATE" if n else "RECREATE"
        df = ROOT.RDataFrame(N).Define(
            "FullEventId", "static_cast<ULong64_t>(rdfentry_)"
        )
        df = df.Define("valid", "true")
        df = df.Define("period", f"static_cast<int>({ERA_IDS[ERA]})")
        df = df.Define("event", "static_cast<ULong64_t>(rdfentry_)")
        if source == "Central":
            df = df.Define("x", "static_cast<float>(rdfentry_)")
            x_column = "x"
        else:
            # As the fused layout stores it: the difference to the central tree.
            df = df.Define("x__delta", f"{SHIFT[scale]}f")
            x_column = "x__delta"
        df.Snapshot(
            tree,
            anatuple,
            ["FullEventId", "valid", "period", "event", x_column],
            options,
        )
        # As AnalysisCacheProducer writes a cache: one row per anaTuple row, with its FullEventId.
        df = ROOT.RDataFrame(N).Define(
            "score", f"static_cast<float>(rdfentry_ + {CACHE_OFFSET[tree]})"
        )
        df = df.Define("FullEventId", "static_cast<ULong64_t>(rdfentry_)")
        df.Snapshot(tree, cache, ["FullEventId", "score"], options)
    if record is not None:
        f = ROOT.TFile.Open(anatuple, "UPDATE")
        f.WriteTObject(ROOT.TNamed(RECORD_NAME, record_json(record)), RECORD_NAME)
        f.Close()
    return anatuple, cache


def mark_unfilled(cache, unfilled_rows):
    """Give the listed rows of the cache trees the FullEventId of a row no producer computed."""
    from FLAF.Analysis.AnalysisCacheProducer import UNFILLED_EVENT_ID
    from FLAF.Common.TupleHelpers import writeTree

    with uproot.open(cache) as f:
        trees = {key: f[key].arrays(library="np") for key in f.keys(cycle=False)}
    with uproot.recreate(cache) as f:
        for key, arrays in trees.items():
            for row in unfilled_rows.get(key, []):
                arrays["FullEventId"][row] = UNFILLED_EVENT_ID
            writeTree(f, key, arrays)


def make_setup(compute):
    global_params = {
        "era": ERA,
        "corrections": {},
        "compute_rel_weights": False,
        "compute_unc_variations": True,
        "nano_version": "v12",
        "met_type": "PuppiMET",
    }
    if compute is not None:
        global_params["kinematic_variations"] = {
            "compute": compute,
            "interface": "interface.py",
        }
    return types.SimpleNamespace(
        global_params=global_params,
        weights_config={"norm": {}, "shape": {"JES": {"name": "CMS_scale_j_{}"}}},
        hists={},
        histTuple_plot_vars=[],
        histTuple_fullres_vars=[],
        law_run_version="test",
        datasets={"TT_ds": {"process_name": "TT", "process_group": "backgrounds"}},
        base_processes={"TT": {}},
        get_processors=lambda *args, **kwargs: ({}, {}),
    )


class CreateHistTuple(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        with open(os.path.join(self.tmp.name, "interface.py"), "w") as f:
            f.write(INTERFACE)
        self.env = mock.patch.dict(os.environ, {"ANALYSIS_PATH": self.tmp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def run_histtuple(
        self,
        compute,
        record={"kinematic_corrections": {}},
        nThreads=1,
        unfilled_rows=None,
        definition=None,
    ):
        anatuple, cache = write_inputs(self.tmp.name, record)
        if unfilled_rows:
            mark_unfilled(cache, unfilled_rows)
        options = ROOT.RDF.RSnapshotOptions()
        options.fMode = "RECREATE"
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir, exist_ok=True)
        files = HistTupleProducer.createHistTuple(
            setup=make_setup(compute),
            dataset_name="TT_ds",
            inFileName=anatuple,
            cacheFileNames={"dnn": cache},
            aggregatedCacheNames={},
            snapshotOptions=options,
            range=None,
            evtIds=None,
            histTupleDef=definition or histtuple_def(),
            isData=False,
            workingDir=out_dir,
            nThreads=nThreads,
        )
        result = {}
        for file_name in files:
            with uproot.open(file_name) as f:
                for key in f.keys(cycle=False):
                    result[key] = f[key].arrays(
                        ["FullEventId", "x", "score"], library="np"
                    )
        return result

    def check_outputs(self, result):
        self.assertEqual(sorted(result), sorted(TREES.values()))
        for (source, scale), tree in TREES.items():
            with self.subTest(tree=tree):
                arrays = result[tree]
                order = arrays["FullEventId"].argsort()
                self.assertEqual(
                    list(arrays["x"][order]), [i + SHIFT[scale] for i in range(N)]
                )
                self.assertEqual(
                    list(arrays["score"][order]),
                    [float(i + CACHE_OFFSET[tree]) for i in range(N)],
                )

    def test_without_block(self):
        self.check_outputs(self.run_histtuple(None))

    def test_jes_computed_multithreaded(self):
        try:
            self.check_outputs(self.run_histtuple(["JES"], nThreads=2))
            self.assertTrue(ROOT.IsImplicitMTEnabled())
        finally:
            ROOT.DisableImplicitMT()

    def test_jes_computed(self):
        self.check_outputs(self.run_histtuple(["JES"]))

    def test_central_computed(self):
        self.check_outputs(self.run_histtuple(["Central"]))

    def test_everything_computed_needs_no_record(self):
        self.check_outputs(self.run_histtuple(["Central", "JES"], record=None))

    def test_mixed_without_record_raises(self):
        with self.assertRaisesRegex(RuntimeError, RECORD_NAME):
            self.run_histtuple(["JES"], record=None)

    def test_unfilled_cache_row_of_a_selected_event_raises(self):
        for compute, tree in [
            (None, "Events"),
            (None, "Events__JES__Up"),
            (["JES"], "Events__JES__Up"),
        ]:
            with self.subTest(compute=compute):
                with self.assertRaisesRegex(RuntimeError, "no computed cache row"):
                    self.run_histtuple(compute, unfilled_rows={tree: [3]})

    def test_unfilled_cache_row_of_an_unselected_event_is_ignored(self):
        definition = histtuple_def()
        definition.GetDfw = lambda df, *a, **k: Utilities.DataFrameWrapper(
            df.Filter("FullEventId != 3"), ["FullEventId", "x", "score"]
        )
        for compute in [None, ["JES"]]:
            with self.subTest(compute=compute):
                result = self.run_histtuple(
                    compute,
                    unfilled_rows={tree: [3] for tree in TREES.values()},
                    definition=definition,
                )
                self.assertNotIn(3, list(result["Events"]["FullEventId"]))

    def test_mixed_with_other_corrections_raises(self):
        record = {"kinematic_corrections": {"JEC": {"options": {}}}}
        with self.assertRaisesRegex(RuntimeError, "JEC is applied at production only"):
            self.run_histtuple(["JES"], record=record)


BAD_MET_RUNS = [100, 199]
# (run, NanoAOD Flag_ecalBadCalibFilter) per event; the recomputed flag passes every event here.
DATA_EVENTS = [
    (50, True),
    (50, False),
    (150, True),
    (150, False),
    (250, False),
    (250, True),
]
DATA_INTERFACE = """
def apply(df, source, scale, *, computed, corrections, setup, isData):
    if not computed:
        return df
    df = df.Define("PuppiMET_p4", "LorentzVectorM(20., 0., 0., 0.)")
    return df.Define("Jet_p4", "ROOT::VecOps::RVec<LorentzVectorM>()")
"""


class BadMETFilter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        with open(os.path.join(self.tmp.name, "interface.py"), "w") as f:
            f.write(DATA_INTERFACE)
        self.env = mock.patch.dict(os.environ, {"ANALYSIS_PATH": self.tmp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_waived_flag(self):
        import FLAF.Common.BaselineSelection as Baseline

        self.assertEqual(
            Baseline.waiveBadMETflag(
                ["Flag_goodVertices", "Flag_ecalBadCalibFilter"], [1, 2]
            ),
            [
                "Flag_goodVertices",
                "((run >= 1 && run <= 2) || Flag_ecalBadCalibFilter)",
            ],
        )

    def write_data_anatuple(self, record=None):
        anatuple = os.path.join(self.tmp.name, "anaTuple.root")
        runs = "{" + ", ".join(str(r) for r, _ in DATA_EVENTS) + "}"
        flags = "{" + ", ".join("true" if f else "false" for _, f in DATA_EVENTS) + "}"
        df = ROOT.RDataFrame(len(DATA_EVENTS))
        df = df.Define("FullEventId", "static_cast<ULong64_t>(rdfentry_)")
        df = df.Define("valid", "true")
        df = df.Define("period", f"static_cast<int>({ERA_IDS[ERA]})")
        df = df.Define("event", "static_cast<ULong64_t>(rdfentry_)")
        df = df.Define("x", "static_cast<float>(rdfentry_)")
        df = df.Define(
            "run", f"static_cast<UInt_t>(std::vector<int>{runs}.at(rdfentry_))"
        )
        df = df.Define(
            "Flag_ecalBadCalibFilter", f"std::vector<int>{flags}.at(rdfentry_) != 0"
        )
        df = df.Define("Jet_neEmEF", "ROOT::RVecF()")
        df = df.Define("Jet_chEmEF", "ROOT::RVecF()")
        columns = ["FullEventId", "valid", "period", "event", "x", "run"]
        columns += ["Flag_ecalBadCalibFilter", "Jet_neEmEF", "Jet_chEmEF"]
        df.Snapshot("Events", anatuple, columns)
        if record is not None:
            f = ROOT.TFile.Open(anatuple, "UPDATE")
            f.WriteTObject(ROOT.TNamed(RECORD_NAME, record_json(record)), RECORD_NAME)
            f.Close()
        return anatuple

    def run_data(self, anatuple, compute):
        setup = make_setup(compute)
        setup.global_params["compute_unc_variations"] = False
        setup.global_params["MET_flags"] = ["Flag_ecalBadCalibFilter"]
        setup.global_params["badMET_flag_runs"] = BAD_MET_RUNS
        definition = histtuple_def()
        definition.GetDfw = lambda df, *a, **k: Utilities.DataFrameWrapper(
            df, ["FullEventId", "x"]
        )
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir, exist_ok=True)
        files = HistTupleProducer.createHistTuple(
            setup=setup,
            dataset_name="data",
            inFileName=anatuple,
            cacheFileNames={},
            aggregatedCacheNames={},
            snapshotOptions=ROOT.RDF.RSnapshotOptions(),
            range=None,
            evtIds=None,
            histTupleDef=definition,
            isData=True,
            workingDir=out_dir,
        )
        with uproot.open(files[0]) as f:
            return sorted(f["Events"]["FullEventId"].array(library="np").tolist())

    def test_computed_central_of_data(self):
        kept = self.run_data(self.write_data_anatuple(), ["Central"])
        # Out of the runs NanoAOD's flag cuts (events 1, 4); in them the recomputed one passes.
        self.assertEqual(kept, [0, 2, 3, 5])

    def test_waived_file_with_central_from_file_raises(self):
        record = {"kinematic_corrections": {}, "bad_met_filter_waived": BAD_MET_RUNS}
        anatuple = self.write_data_anatuple(record)
        with self.assertRaisesRegex(RuntimeError, "bad-MET"):
            self.run_data(anatuple, [])

    def test_waived_runs_differ_from_configuration(self):
        record = {"kinematic_corrections": {}, "bad_met_filter_waived": [100, 150]}
        anatuple = self.write_data_anatuple(record)
        with self.assertRaisesRegex(RuntimeError, "bad-MET runs"):
            self.run_data(anatuple, ["Central"])

    def test_waived_runs_as_configured(self):
        record = {"kinematic_corrections": {}, "bad_met_filter_waived": BAD_MET_RUNS}
        kept = self.run_data(self.write_data_anatuple(record), ["Central"])
        self.assertEqual(kept, [0, 2, 3, 5])

    def test_file_without_waiver_with_central_from_file(self):
        record = {"kinematic_corrections": {}, "bad_met_filter_waived": None}
        kept = self.run_data(self.write_data_anatuple(record), [])
        self.assertEqual(kept, list(range(len(DATA_EVENTS))))


if __name__ == "__main__":
    unittest.main()
