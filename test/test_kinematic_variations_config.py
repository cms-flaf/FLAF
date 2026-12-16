#!/usr/bin/env python3
"""Common/KinematicVariations.py: the `kinematic_variations` block of global.yaml. Plain Python,
no ROOT."""

import os
import sys
import unittest

import pytest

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


@pytest.mark.needs_root
class Record(unittest.TestCase):
    def check(self, produced, own):
        from FLAF.Common.KinematicVariations import check_record

        check_record({"kinematic_corrections": produced}, own, "anaTuple.root")

    def met(self, met_type):
        return {"MET": {"options": {"met_type": met_type}}}

    def test_met_type_differs(self):
        jec = {"JEC": {"options": {}}}
        with self.assertRaisesRegex(RuntimeError, "met_type PFMET.*gives PuppiMET"):
            self.check({**jec, **self.met("PFMET")}, {**jec, **self.met("PuppiMET")})

    def test_missing_correction_is_named(self):
        # MET comes after eleES in code-point order, but it is checked last.
        produced = {"eleES": {"options": {}}, **self.met("PuppiMET")}
        with self.assertRaisesRegex(
            RuntimeError, "eleES is applied at production only"
        ):
            self.check(produced, {})

    def test_object_corrections_at_production(self):
        from FLAF.Common.KinematicVariations import check_production_corrections

        computed_central = make({"compute": ["Central", "JER"]})
        with self.assertRaisesRegex(RuntimeError, r"\['btag', 'mu'\]"):
            check_production_corrections(
                computed_central, ["lumi", "mu", "btag", "JEC"]
            )
        check_production_corrections(computed_central, ["lumi", "JEC", "pu"])
        # Only shifts computed: production selects its objects on its own Central.
        check_production_corrections(make({"compute": ["JER"]}), ["mu", "btag"])

    def test_same(self):
        record = {"JEC": {"options": {}}, **self.met("PuppiMET")}
        self.check(record, record)


@pytest.mark.needs_root
class StandardInputColumns(unittest.TestCase):
    def test_create_reco_p4_inputs(self):
        # CreateRecoP4 reads these beyond the four-momenta, also without JEC/JER.
        from types import SimpleNamespace

        from FLAF.Common.KinematicVariations import standard_input_columns

        corrections = SimpleNamespace(kinematicInputBranches=lambda: [])
        columns = standard_input_columns(corrections, {"nano_version": "v12"}, False)
        self.assertTrue(
            {"Muon_bsConstrainedPt", "FatJet_msoftdrop", "SubJet_pt"} <= set(columns)
        )


@pytest.mark.needs_root
class KinematicStages(unittest.TestCase):
    DOWNSTREAM = ["AnaTuple", "AnalysisCache", "HistTuple"]

    def check(self, compute, corrections, stage="HistTuple"):
        from FLAF.Common.KinematicVariations import check_kinematic_corrections

        variations = make({"compute": compute} if compute else None)
        check_kinematic_corrections(variations, {"corrections": corrections}, stage)

    def test_computed_needs_the_stage(self):
        self.check(
            ["JER"],
            {
                "JEC": {"stages": self.DOWNSTREAM},
                "JER": {"stages": self.DOWNSTREAM, "apply_jet_horns_fix": True},
                "mu": {"stage": "AnaTuple"},
            },
        )
        self.check(["Central"], {"JEC": {"stage": "AnalysisCache"}}, "AnalysisCache")
        with self.assertRaisesRegex(
            RuntimeError, r"\['eleES', 'metUnclustered'\] are not applied there"
        ):
            self.check(
                ["JER"],
                {
                    "JEC": {"stages": self.DOWNSTREAM},
                    "eleES": {"stages": ["AnaTuple", "HistTuple"]},
                    "metUnclustered": {"stage": "AnaTuple"},
                },
                "AnalysisCache",
            )

    def test_nothing_computed_is_unchecked(self):
        # Must not break: today's configurations, HH_bbWW main's eleES at AnalysisCache included.
        self.check(
            [], {"JEC": {"stage": "AnaTuple"}, "btag": {"stages": self.DOWNSTREAM}}
        )
        self.check(
            [], {"eleES": {"stages": ["AnaTuple", "AnalysisCache"]}}, "AnalysisCache"
        )


if __name__ == "__main__":
    unittest.main()
