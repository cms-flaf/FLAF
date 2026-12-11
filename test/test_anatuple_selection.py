#!/usr/bin/env python3
"""Common/AnaTupleSelection.py: the cuts of a sample from the rules of anaTuple.selection, and
the OR of the HLT paths of the active triggers."""

import os
import sys
import unittest

import pytest

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

from FLAF.Common.AnaTupleSelection import (  # noqa: E402
    active_trigger_paths,
    check_selection,
    define_active_trigger_or,
    selection_cuts,
)

SELECTION = {
    "loose_id": {"Muon": "Muon_looseId"},
    "cuts": {"object_counts": "nMuonLoose >= 2", "active_triggers": True},
    "apply": [
        {
            "match": {"dataset": "DYto2Mu_*", "process_group": "backgrounds"},
            "cuts": ["object_counts"],
        },
        {"match": {"process_group": "signals"}, "cuts": []},
        {
            "match": {"process_group": ["data", "backgrounds"]},
            "cuts": ["object_counts", "active_triggers"],
        },
    ],
}


def sample(process_group, process="P"):
    return {"process_group": process_group, "process_name": process}


class Rules(unittest.TestCase):
    def test_first_matching_rule(self):
        self.assertEqual(
            selection_cuts(SELECTION, "GluGluToRadion_M300", sample("signals")), []
        )
        self.assertEqual(
            selection_cuts(SELECTION, "Muon_Run2022F", sample("data", "data")),
            ["object_counts", "active_triggers"],
        )
        self.assertEqual(
            selection_cuts(SELECTION, "TTto2L2Nu", sample("backgrounds", "TT")),
            ["object_counts", "active_triggers"],
        )
        # The exception placed first: a dataset pattern and a group, both required.
        self.assertEqual(
            selection_cuts(SELECTION, "DYto2Mu_MLL-50", sample("backgrounds", "DY")),
            ["object_counts"],
        )

    def test_match_by_process(self):
        selection = {
            "cuts": {"c": "x"},
            "apply": [
                {"match": {"process": ["TT", "ST"]}, "cuts": ["c"]},
                {
                    "match": {"process_group": ["backgrounds", "signals", "data"]},
                    "cuts": [],
                },
            ],
        }
        self.assertEqual(
            selection_cuts(selection, "ds", sample("backgrounds", "ST")), ["c"]
        )
        self.assertEqual(
            selection_cuts(selection, "ds", sample("backgrounds", "DY")), []
        )

    def test_no_matching_rule_raises(self):
        selection = {
            "cuts": {},
            "apply": [{"match": {"process_group": "signals"}, "cuts": []}],
        }
        with self.assertRaisesRegex(RuntimeError, "No rule .* TTto2L2Nu"):
            selection_cuts(selection, "TTto2L2Nu", sample("backgrounds", "TT"))

    def test_invalid_blocks_raise(self):
        for selection, message in [
            ([], "mapping"),
            ({"cuts": {}}, "'apply'"),
            ({"cuts": {}, "apply": []}, "non-empty list"),
            ({"cuts": {}, "apply": [{"match": {"process_group": "data"}}]}, "exactly"),
            ({"cuts": {}, "apply": [{"match": {}, "cuts": []}]}, "non-empty mapping"),
            (
                {"cuts": {}, "apply": [{"match": {"group": "data"}, "cuts": []}]},
                "group",
            ),
            (
                {
                    "cuts": {"a": "x"},
                    "apply": [{"match": {"process": "TT"}, "cuts": ["b"]}],
                },
                "'b'",
            ),
        ]:
            with self.subTest(selection=selection):
                with self.assertRaisesRegex(RuntimeError, message):
                    check_selection(selection)


TRIGGERS = {
    "singleIsoMu": {"path": ["HLT_IsoMu24"]},
    "singleEle": {
        "path_MC": ["HLT_Ele30_WPTight_Gsf"],
        "path_data": ["HLT_Ele30_WPTight_Gsf", "HLT_Ele32_WPTight_Gsf"],
    },
    "inactive": {"path": ["HLT_PFHT1050"]},
}
GLOBAL = {
    "triggers": {
        "mu": ["singleIsoMu"],
        "e": ["singleEle"],
        "eMu": ["singleIsoMu", "singleEle"],
    }
}


class ActiveTriggers(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(
            active_trigger_paths(GLOBAL, TRIGGERS, is_data=False),
            ["HLT_Ele30_WPTight_Gsf", "HLT_IsoMu24"],
        )
        self.assertEqual(
            active_trigger_paths(GLOBAL, TRIGGERS, is_data=True),
            ["HLT_Ele30_WPTight_Gsf", "HLT_Ele32_WPTight_Gsf", "HLT_IsoMu24"],
        )

    def test_undefined_trigger_raises(self):
        with self.assertRaisesRegex(RuntimeError, "singleTau"):
            active_trigger_paths(
                {"triggers": {"tauTau": ["singleTau"]}}, TRIGGERS, False
            )

    @pytest.mark.needs_root
    def test_or_column(self):
        import ROOT

        df = ROOT.RDataFrame(4)
        df = df.Define("HLT_IsoMu24", "rdfentry_ == 1")
        df = df.Define("HLT_Ele30_WPTight_Gsf", "rdfentry_ == 2")
        paths = ["HLT_Ele30_WPTight_Gsf", "HLT_Ele32_WPTight_Gsf", "HLT_IsoMu24"]
        data = define_active_trigger_or(df, paths, True, "HLT_active")
        self.assertEqual(
            [bool(x) for x in data.AsNumpy(["HLT_active"])["HLT_active"]],
            [False, True, True, False],
        )
        with self.assertRaisesRegex(RuntimeError, "HLT_Ele32_WPTight_Gsf"):
            define_active_trigger_or(df, paths, False, "HLT_active")


if __name__ == "__main__":
    unittest.main()
