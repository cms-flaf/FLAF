"""Unit tests for shared FLAF fixes introduced alongside H->mumu sync:
- CrossSectionDB MH-suffixed Higgs BR and XS records (_MH125 vs _MH125p38/_MH125p40)
- Per-leg dRMatching override in Triggers.ApplyTriggers
- ApplyJetVetoMap using corrected Jet_p4 pT instead of raw Jet_pt
"""

import os
import sys
import tempfile
import unittest

import pytest
import yaml

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

from FLAF.Common.CrossSectionDB import CrossSectionDB  # noqa: E402


class TestCrossSectionMHSuffixes(unittest.TestCase):
    def test_mh125_and_mh125p38_values_and_aliases(self):
        xs_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "config",
            "crossSections13p6TeV.yaml",
        )
        db = CrossSectionDB([xs_path])

        # YR5 mH = 125.00 GeV values for H -> mumu sync
        self.assertAlmostEqual(db.getValue("BR_H_mumu_MH125"), 2.16e-4, places=10)
        self.assertAlmostEqual(db.getValue("GluGlutoH_MH125"), 51.72, places=6)
        self.assertAlmostEqual(db.getValue("VBFH_MH125"), 4.112, places=6)
        self.assertAlmostEqual(
            db.getValue("GluGluHto2Mu_MH125"), 51.72 * 2.16e-4, places=10
        )
        self.assertAlmostEqual(
            db.getValue("VBFHto2Mu_MH125"), 4.112 * 2.16e-4, places=10
        )

        # HH convention mH = 125.38 / 125.40 GeV preserved verbatim by aliases
        self.assertAlmostEqual(
            db.getValue("GluGlutoH"), db.getValue("GluGlutoH_MH125p38"), places=10
        )
        self.assertAlmostEqual(
            db.getValue("VBFH"), db.getValue("VBFH_MH125p38"), places=10
        )
        self.assertAlmostEqual(
            db.getValue("BR_H_mumu"), db.getValue("BR_H_mumu_MH125p40"), places=10
        )
        self.assertAlmostEqual(
            db.getValue("GluGluHto2Mu"), db.getValue("GluGluHto2Mu_MH125p38"), places=10
        )
        self.assertAlmostEqual(
            db.getValue("VBFHto2Mu"), db.getValue("VBFHto2Mu_MH125p38"), places=10
        )


@pytest.mark.needs_root
class TestTriggerPerLegDR(unittest.TestCase):
    def test_leg_drmatching_override(self):
        import ROOT
        from FLAF.Common import BaselineSelection
        from FLAF.Common.triggerSel import Triggers

        BaselineSelection.Initialize(loadTF=False)
        trig_cfg = {
            "singleMu": {
                "path": ["HLT_IsoMu24"],
                "legs": [
                    {
                        "offline_obj": {"cut": "{obj}_pt > 26"},
                        "online_obj": {"cut": "TrigObj_id == 13"},
                        "dRMatching": 0.1,
                    }
                ],
            }
        }
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
            yaml.safe_dump(trig_cfg, tf)
            trig_path = tf.name
        try:
            # Place TrigObj at dR = 0.25 from mu1: matches default 0.4, fails leg override 0.1
            df = ROOT.RDataFrame(1)
            df = df.Define("HLT_IsoMu24", "true")
            df = df.Define("mu1_pt", "40.f")
            df = df.Define("mu1_p4", "LorentzVectorM(40.f, 0.0f, 0.0f, 0.10566f)")
            df = df.Define("TrigObj_id", "RVecI{13}")
            df = df.Define(
                "TrigObj_p4", "RVecLV{LorentzVectorM(40.f, 0.25f, 0.0f, 0.f)}"
            )
            trig = Triggers(trig_path, deltaR_matching=0.4)
            df_out, _ = trig.ApplyTriggers(df, ["mu1"], isData=False)
            matched = bool(
                df_out.Take["bool"]("mu1_HasMatching_singleMu").GetValue()[0]
            )
            self.assertFalse(matched)
        finally:
            os.unlink(trig_path)


@pytest.mark.needs_root
class TestJetVetoMapUsesCorrectedPt(unittest.TestCase):
    def test_veto_map_uses_jet_p4_pt_not_raw_jet_pt(self):
        import ROOT
        from FLAF.Common import BaselineSelection

        BaselineSelection.Initialize(loadTF=False)
        df = ROOT.RDataFrame(1)
        # Jet 0: raw Jet_pt = 12 (< 15), corrected Jet_p4 pt = 18 (> 15), inside veto region -> MUST be flagged!
        # Jet 1: raw Jet_pt = 18 (> 15), corrected Jet_p4 pt = 12 (< 15), inside veto region -> MUST NOT be flagged!
        df = df.Define("Jet_pt", "RVecF{12.f, 18.f}")
        df = df.Define(
            "Jet_p4",
            "RVecLV{LorentzVectorM(18.f, 0.5f, 0.5f, 2.f), LorentzVectorM(12.f, -0.5f, -0.5f, 2.f)}",
        )
        df = df.Define("Jet_neHEF", "RVecF{0.1f, 0.1f}")
        df = df.Define("Jet_neEmEF", "RVecF{0.1f, 0.1f}")
        df = df.Define("Jet_chHEF", "RVecF{0.5f, 0.5f}")
        df = df.Define("Jet_chEmEF", "RVecF{0.1f, 0.1f}")
        df = df.Define("Jet_muEF", "RVecF{0.0f, 0.0f}")
        df = df.Define("Jet_chMultiplicity", "ROOT::VecOps::RVec<UChar_t>{5, 5}")
        df = df.Define("Jet_neMultiplicity", "ROOT::VecOps::RVec<UChar_t>{5, 5}")
        df = df.Define("Jet_isInsideVetoRegion", "RVecB{true, true}")
        df = df.Define("Muon_p4", "RVecLV{}")
        df = df.Define("Muon_isPFcand", "RVecB{}")

        df = BaselineSelection.ApplyJetVetoMap(df, apply_filter=False, isV12=False)
        vm = list(df.Take["RVecB"]("Jet_vetoMap").GetValue()[0])
        self.assertEqual(vm, [True, False])


if __name__ == "__main__":
    unittest.main()
