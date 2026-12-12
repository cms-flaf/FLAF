#!/usr/bin/env python3
"""The variation_config record and the trigger-object collections through FuseAnaTuples and
MergeAnaTuples.

- The record written into the central output of the producer reaches the fused file once, under
  its own name; the merge copies it into every output and refuses inputs that disagree on it or
  that have it only in part.
- Trigger-object arrays declared shift-invariant are stored in the central tree only, and stay
  plain arrays with one counter per collection through the fuse step and the merge.

Needs ROOT, uproot and awkward: run inside an analysis environment (source env.sh).
"""

import os
import sys
import tempfile
import types
import unittest

import pytest

pytestmark = pytest.mark.needs_root

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

import ROOT
import uproot

from FLAF.AnaProd.FuseAnaTuples import fuseAnaTuples
from FLAF.AnaProd.MergeAnaTuples import mergeAnaTuples
from FLAF.Common.KinematicVariations import RECORD_NAME, read_record, record_json
from FLAF.Common.Setup import ERA_IDS

ROOT.gROOT.SetBatch(True)
ROOT.gROOT.ProcessLine(f".include {flaf_repo}")
ROOT.gInterpreter.Declare('#include "include/Utilities.h"')

ERA = "Run3_2022EE"
N_EVENTS = 10
SELECTED = {
    ("Central", "Central"): [0, 2, 3, 5, 6, 7, 8],
    ("JES", "Up"): [0, 1, 2, 3, 5, 6, 7, 8, 9],
    ("JES", "Down"): [0, 2, 3, 6, 7],
}
RECORD = {
    "kinematic_corrections": {"JEC": {"options": {}}},
    "stored_variations": ["JES__Down", "JES__Up"],
}


def record_with_payload(path, sha256):
    jec = {"options": {}, "provider": {"args": [{"file": path, "sha256": sha256}]}}
    return {**RECORD, "kinematic_corrections": {"JEC": jec}}


TRIGGER_OBJECT_COLUMNS = ["TrigObjMu_pt", "TrigObjMu_SingleMu"]


def write_variation(path, entries, variation, event_offset=0, record=None):
    """A per-variation output as anaTupleProducer writes it."""
    selection = " || ".join(f"rdfentry_ == {e}" for e in entries) or "false"
    shift = {"Up": 0.5, "Down": -0.5}.get(variation[1], 0.0)
    df = ROOT.RDataFrame(N_EVENTS).Filter(selection)
    df = df.Define(
        "FullEventId", f"static_cast<ULong64_t>({1000 + event_offset} + rdfentry_)"
    )
    df = df.Define("run", "static_cast<UInt_t>(360000)")
    df = df.Define("luminosityBlock", "static_cast<UInt_t>(1)")
    df = df.Define("event", f"static_cast<ULong64_t>({event_offset} + rdfentry_)")
    df = df.Define("period", f"static_cast<int>({ERA_IDS[ERA]})")
    df = df.Define("met_pt", f"static_cast<float>(50. + rdfentry_ + {shift})")
    # Trigger objects: the same in every variation, 0-2 per event.
    df = df.Define(
        "TrigObjMu_pt",
        "ROOT::RVecF(rdfentry_ % 3, static_cast<float>(20 + rdfentry_))",
    )
    df = df.Define(
        "TrigObjMu_SingleMu", "ROOT::RVec<bool>(rdfentry_ % 3, rdfentry_ % 2 == 0)"
    )
    columns = [
        "FullEventId",
        "run",
        "luminosityBlock",
        "event",
        "period",
        "met_pt",
    ] + TRIGGER_OBJECT_COLUMNS
    df.Snapshot("Events", path, columns)
    output = ROOT.TFile.Open(path, "UPDATE")
    report = ROOT.TH1D("Report", "Report", 1, 0, 1)
    report.SetBinContent(1, len(entries))
    output.WriteTObject(report, "Report", "Overwrite")
    if record is not None:
        output.WriteTObject(
            ROOT.TNamed(RECORD_NAME, record_json(record)), RECORD_NAME, "Overwrite"
        )
    output.Close()


def run_fuse(work_dir, selected=SELECTED, record=RECORD, event_offset=0):
    raw_dir = os.path.join(work_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    reference = os.path.join(raw_dir, "reference.root")
    ROOT.RDataFrame(N_EVENTS).Define(
        "FullEventId", f"static_cast<ULong64_t>({1000 + event_offset} + rdfentry_)"
    ).Snapshot("Events", reference, ["FullEventId"])
    output_files = []
    for variation, entries in selected.items():
        path = os.path.join(raw_dir, f"{variation[0]}_{variation[1]}.root")
        # As the producer: the record goes into the central output only.
        write_variation(
            path,
            entries,
            variation,
            event_offset,
            record if variation[0] == "Central" else None,
        )
        output_files.append(
            {"unc_source": variation[0], "unc_scale": variation[1], "file_name": path}
        )
    config = {
        "output_files": output_files,
        "reference_file": reference,
        "tree_name": "Events",
        "full_event_id_column": "FullEventId",
        "shift_invariant_columns": ["^(TrigObjMu)_"],
    }
    fused_dir = os.path.join(work_dir, "fused")
    os.makedirs(fused_dir, exist_ok=True)
    fuseAnaTuples(
        config=config, work_dir=fused_dir, tuple_output="anaTuple.root", verbose=0
    )
    return os.path.join(fused_dir, "anaTuple.root")


def run_merge(work_dir, inputs, n_outputs=2):
    os.makedirs(work_dir, exist_ok=True)
    outputs = [os.path.join(work_dir, f"merged_{n}.root") for n in range(n_outputs)]
    mergeAnaTuples(
        setup=types.SimpleNamespace(global_params={"era": ERA}),
        dataset_name="data",
        is_data=True,
        work_dir=work_dir,
        input_reports={},
        input_roots=inputs,
        root_outputs=outputs,
        runs=[],
    )
    return outputs


def key_names(path):
    with uproot.open(path) as f:
        return {key.split(";")[0] for key in f.keys(recursive=False)}


class Fuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.fused = run_fuse(os.path.join(cls.tmp.name, "fuse"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_record_once_under_its_name(self):
        self.assertEqual(read_record(self.fused), RECORD)
        self.assertEqual(
            sorted(k for k in key_names(self.fused) if k.startswith(RECORD_NAME)),
            [RECORD_NAME],
        )

    def test_trigger_objects_in_the_central_tree_only(self):
        with uproot.open(self.fused) as f:
            central = f["Events"]
            self.assertEqual(central["TrigObjMu_pt"].typename, "float[]")
            self.assertEqual(central["TrigObjMu_SingleMu"].typename, "bool[]")
            self.assertIn("nTrigObjMu", central.keys())
            for tree in ["Events__JES__Up", "Events__JES__Down"]:
                self.assertFalse(
                    [k for k in f[tree].keys() if k.startswith("TrigObjMu")], tree
                )
            # Event 1 is selected in JES Up only: its placeholder row carries its objects.
            arrays = central.arrays(["FullEventId", "TrigObjMu_pt"], library="np")
            row = list(arrays["FullEventId"]).index(1001)
            self.assertEqual(list(arrays["TrigObjMu_pt"][row]), [21.0])


class Merge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        central_only = {("Central", "Central"): SELECTED[("Central", "Central")]}
        cls.fused = {}
        for label, record, offset in [
            ("a", RECORD, 0),
            ("b", RECORD, 100),
            ("other", {**RECORD, "stored_variations": []}, 200),
            # The same payload unpacked under the job directory of another job, and another one.
            ("job1", record_with_payload("/job_1/bundle/mu.json", "aa"), 500),
            ("job2", record_with_payload("/job_2/bundle/mu.json", "aa"), 600),
            ("changed", record_with_payload("/job_2/bundle/mu.json", "bb"), 700),
            ("none", None, 300),
            ("none2", None, 400),
        ]:
            cls.fused[label] = run_fuse(
                os.path.join(cls.tmp.name, label), central_only, record, offset
            )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_record_in_every_output(self):
        outputs = run_merge(
            os.path.join(self.tmp.name, "merge_ab"),
            [self.fused["a"], self.fused["b"]],
        )
        for output in outputs:
            with self.subTest(output=os.path.basename(output)):
                self.assertEqual(read_record(output), RECORD)
                with uproot.open(output) as f:
                    events = f["Events"]
                    self.assertEqual(events["TrigObjMu_pt"].typename, "float[]")
                    self.assertEqual(events["TrigObjMu_SingleMu"].typename, "bool[]")
                    counters = {
                        events[c].count_branch.name
                        for c in TRIGGER_OBJECT_COLUMNS
                        if events[c].count_branch is not None
                    }
                    self.assertEqual(len(counters), 1, counters)

    def test_differing_records_raise(self):
        with self.assertRaisesRegex(RuntimeError, "differs"):
            run_merge(
                os.path.join(self.tmp.name, "merge_a_other"),
                [self.fused["a"], self.fused["other"]],
            )

    def test_record_in_part_of_the_inputs_raises(self):
        with self.assertRaisesRegex(RuntimeError, RECORD_NAME):
            run_merge(
                os.path.join(self.tmp.name, "merge_a_none"),
                [self.fused["a"], self.fused["none"]],
            )

    def test_payload_paths_of_other_jobs(self):
        outputs = run_merge(
            os.path.join(self.tmp.name, "merge_jobs"),
            [self.fused["job1"], self.fused["job2"]],
        )
        for output in outputs:
            self.assertEqual(
                read_record(output), record_with_payload("/job_1/bundle/mu.json", "aa")
            )

    def test_changed_payload_raises(self):
        with self.assertRaisesRegex(RuntimeError, "differs"):
            run_merge(
                os.path.join(self.tmp.name, "merge_changed"),
                [self.fused["job1"], self.fused["changed"]],
            )

    def test_inputs_without_record(self):
        outputs = run_merge(
            os.path.join(self.tmp.name, "merge_none"),
            [self.fused["none"], self.fused["none2"]],
        )
        for output in outputs:
            self.assertIsNone(read_record(output))


if __name__ == "__main__":
    unittest.main()
