#!/usr/bin/env python3
"""The soft-drop mass of the AK8 jets in each variation: CreateRecoP4 and SelectRecoP4.

FatJet_softDropMass is selected per variation, as <obj>_p4. CreateRecoP4 defines the NanoAOD value as
FatJet_softDropMass_nano; Corrections (jet.py) defines FatJet_softDropMass_<syst> for the jet variations
and the Central value for the others. FatJet_msoftdrop stays the NanoAOD value in every variation.

Needs ROOT: run inside an analysis environment (source env.sh).
"""

import os
import sys
import unittest

import pytest

pytestmark = pytest.mark.needs_root

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

import ROOT

import FLAF.Common.BaselineSelection as Baseline

ROOT.gROOT.SetBatch(True)
ROOT.gInterpreter.Declare(f'#include "{flaf_repo}/include/AnalysisTools.h"')

OBJECTS = ["Jet", "FatJet"]
NANO = [100.0, -1.0]


def _df():
    df = ROOT.RDataFrame(1)
    for obj, n in [("Jet", 1), ("FatJet", 2)]:
        for var, value in [("pt", 300.0), ("eta", 0.5), ("phi", 1.0), ("mass", 80.0)]:
            df = df.Define(f"{obj}_{var}", f"RVecF({n}, {value}f)")
    return df.Define("FatJet_msoftdrop", "RVecF{100.f, -1.f}")


class TestSelectRecoSoftDropMass(unittest.TestCase):
    def setUp(self):
        self.saved = Baseline.ana_reco_object_collections["v12"]
        Baseline.ana_reco_object_collections["v12"] = OBJECTS

    def tearDown(self):
        Baseline.ana_reco_object_collections["v12"] = self.saved

    def _values(self, df, syst):
        df = Baseline.SelectRecoP4(df, syst)
        sd = df.Take["ROOT::RVecF"]("FatJet_softDropMass")
        ms = df.Take["ROOT::RVecF"]("FatJet_msoftdrop")
        return [float(x) for x in sd.GetValue()[0]], [
            float(x) for x in ms.GetValue()[0]
        ]

    def test_each_variation_selects_its_own_soft_drop_mass(self):
        df = Baseline.CreateRecoP4(_df())
        corrected = {
            "Central": [112.0, -1.0],
            "JES_TotalUp": [113.0, -1.0],
            "EleUp": [112.0, -1.0],
        }
        for syst, values in corrected.items():
            for obj in OBJECTS:
                df = df.Define(f"{obj}_p4_{syst}", f"{obj}_p4_nano")
            df = df.Define(
                f"FatJet_softDropMass_{syst}",
                "RVecF{" + ", ".join(f"{v}f" for v in values) + "}",
            )
        self.assertEqual(self._values(df, "nano"), (NANO, NANO))
        for syst, values in corrected.items():
            self.assertEqual(self._values(df, syst), (values, NANO), syst)

    def test_a_variation_without_its_soft_drop_mass_fails(self):
        df = Baseline.CreateRecoP4(_df())
        for obj in OBJECTS:
            df = df.Define(f"{obj}_p4_Central", f"{obj}_p4_nano")
        with self.assertRaises(Exception):
            Baseline.SelectRecoP4(df, "Central")


if __name__ == "__main__":
    unittest.main()
