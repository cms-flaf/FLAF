#!/usr/bin/env python3
"""Common/triggerSel.py: a leg matched against a per-type trigger-object collection of the
anaTuple (online_obj.collection, cuts on named bits), and against NanoAOD's TrigObj as before.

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
import yaml

from FLAF.Common.triggerSel import Triggers

ROOT.gROOT.SetBatch(True)
ROOT.gROOT.ProcessLine(f".include {flaf_repo}")
ROOT.gInterpreter.Declare('#include "include/AnalysisTools.h"')

LEG = {"offline_obj": {"cut": "{obj}_pt > 25"}}
TRIGGERS = {
    "singleMu": {
        "path": ["HLT_IsoMu24"],
        "legs": [
            dict(
                LEG, online_obj={"collection": "TrigObjMu", "cut": "TrigObjMu_SingleMu"}
            )
        ],
    },
    "singleMuNano": {
        "path": ["HLT_IsoMu24"],
        "legs": [
            dict(
                LEG,
                online_obj={"cut": "TrigObj_id == 13 && (TrigObj_filterBits & 8) != 0"},
            )
        ],
    },
}
# Per event: phi of the trigger object, its SingleMu bit. The muon is at phi 1.
EVENTS = [(1.02, True), (1.02, False), (2.5, True)]


class Matching(unittest.TestCase):
    def test_collection_and_trigobj(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
            yaml.safe_dump(TRIGGERS, f)
            f.flush()
            triggers = Triggers(f.name)
        phis = "{" + ", ".join(str(p) for p, _ in EVENTS) + "}"
        bits = "{" + ", ".join("true" if b else "false" for _, b in EVENTS) + "}"
        df = ROOT.RDataFrame(len(EVENTS))
        df = df.Define("HLT_IsoMu24", "true")
        df = df.Define("lep1_pt", "30.f")
        df = df.Define("lep1_p4", "LorentzVectorM(30., 0.5, 1., 0.)")
        df = df.Define("phi_obj", f"std::vector<float>{phis}.at(rdfentry_)")
        df = df.Define("bit_obj", f"std::vector<int>{bits}.at(rdfentry_) != 0")
        df = df.Define("TrigObjMu_pt", "ROOT::RVecF{29.f}")
        df = df.Define("TrigObjMu_eta", "ROOT::RVecF{0.5f}")
        df = df.Define("TrigObjMu_phi", "ROOT::RVecF{phi_obj}")
        df = df.Define("TrigObjMu_SingleMu", "ROOT::RVec<bool>{bit_obj}")
        # The same object in NanoAOD's form.
        df = df.Define("TrigObj_id", "ROOT::RVec<unsigned short>{13}")
        df = df.Define("TrigObj_filterBits", "ROOT::RVecI{bit_obj ? 8 : 0}")
        df = df.Define(
            "TrigObj_p4",
            "ROOT::VecOps::RVec<LorentzVectorM>{LorentzVectorM(29., 0.5, phi_obj, 0.)}",
        )
        df, _ = triggers.ApplyTriggers(df, ["lep1"])
        arrays = df.AsNumpy(
            ["lep1_HasMatching_singleMu", "lep1_HasMatching_singleMuNano"]
        )
        expected = [True, False, False]
        self.assertEqual(
            [bool(x) for x in arrays["lep1_HasMatching_singleMu"]], expected
        )
        self.assertEqual(
            [bool(x) for x in arrays["lep1_HasMatching_singleMuNano"]], expected
        )

    def test_missing_collection_raises(self):
        with self.assertRaisesRegex(RuntimeError, "TrigObjTau"):
            Triggers._DefineCollectionP4(ROOT.RDataFrame(1), "TrigObjTau")


if __name__ == "__main__":
    unittest.main()
