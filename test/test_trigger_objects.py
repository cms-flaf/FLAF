"""Common/TriggerObjects.py: the per-type trigger-object collections of the anaTuple.

- The TrigObj_filterBits descriptions of real NanoAOD inputs (v12 MC and data, the HLepRare skim
  that FLAF calls v14, v15 MC; trigobj_filterbits_titles.json) parse, and equal the descriptions
  config/trigger_object_bits.yaml lists for their nano_version; with another nano_version they
  are refused.
- The table gives one name to one CMSSW selection, in every version; a table that does not, and
  an invalid configuration, raise.
- The columns select the objects of one type and one filter bit each, for the Int_t filter bits
  of NanoAOD v12 and the ULong64_t ones of later versions (ROOT).
"""

import json
import os
import sys
import tempfile
import unittest

import pytest

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

from FLAF.Common import TriggerObjects  # noqa: E402

with open(os.path.join(flaf_repo, "test", "trigobj_filterbits_titles.json")) as f:
    REAL_TITLES = json.load(f)
# nano_version of each input, as the era configurations set it.
NANO_VERSION = {
    "v12_MC_2022EE": "v12",
    "v12_data_2022F": "v12",
    "HLepRare_MC_2022EE": "v14",
    "v15_MC_2024": "v15",
}

TITLE = (
    "extra bits of associated information: 0 => 1e (WPTight), 1 => , 2 => 2e for Electron; "
    "0 => TrkIsoVVL, 3 => 1mu, 40 => high bit for Muon"
)
# The same without the bit beyond 32, as in NanoAOD v12, whose filter bits are Int_t.
TITLE_V12 = TITLE.replace(", 40 => high bit", "")
ELE_BITS = {
    0: ("WPTight", "1e (WPTight)", "s0"),
    1: ("Unnamed", "", "s1"),
    2: ("DiEle", "2e", "s2"),
}
# vA describes TITLE, vB describes TITLE_V12.
TABLE = {
    "Ele": {"vA": ELE_BITS, "vB": ELE_BITS},
    "Mu": {
        "vA": {
            0: ("TrkIsoVVL", "TrkIsoVVL", "m0"),
            3: ("SingleMu", "1mu", "m3"),
            40: ("High", "high bit", "m40"),
        },
        "vB": {
            0: ("TrkIsoVVL", "TrkIsoVVL", "m0"),
            3: ("SingleMu", "1mu", "m3"),
        },
    },
}


class Parse(unittest.TestCase):
    def test_real_titles(self):
        for label, entry in REAL_TITLES.items():
            with self.subTest(label=label):
                parsed = TriggerObjects.parse_filter_bits_title(entry["title"])
                for nano_class in ["Electron", "Muon", "Tau", "Jet", "FatJet"]:
                    self.assertIn(nano_class, parsed)
                self.assertEqual(parsed["Muon"][0], "TrkIsoVVL")
                # FatJet bits 0 and 2 are real filters without a description.
                self.assertEqual(parsed["FatJet"][0], "")
                self.assertEqual(parsed["FatJet"][2], "")

    def test_classes_of_every_type_are_known(self):
        nano_classes = {nano_class for _, nano_class in TriggerObjects.TYPES.values()}
        for label, entry in REAL_TITLES.items():
            with self.subTest(label=label):
                parsed = TriggerObjects.parse_filter_bits_title(entry["title"])
                self.assertEqual(set(parsed) - nano_classes, set())

    def test_small_title(self):
        self.assertEqual(
            TriggerObjects.parse_filter_bits_title(TITLE),
            {
                "Electron": {0: "1e (WPTight)", 1: "", 2: "2e"},
                "Muon": {0: "TrkIsoVVL", 3: "1mu", 40: "high bit"},
            },
        )

    def test_unexpected_title_raises(self):
        with self.assertRaisesRegex(RuntimeError, "Unexpected"):
            TriggerObjects.parse_filter_bits_title("trigger bits")
        with self.assertRaisesRegex(RuntimeError, "Cannot parse"):
            TriggerObjects.parse_filter_bits_title(
                "extra bits of associated information: 0 => x"
            )


class CommittedTable(unittest.TestCase):
    def setUp(self):
        self.table = TriggerObjects.load_bit_names()

    def test_real_titles_resolve(self):
        types = [t for t in TriggerObjects.TYPES]
        for label, entry in REAL_TITLES.items():
            with self.subTest(label=label):
                names = TriggerObjects.bit_names(
                    entry["title"], self.table, types, NANO_VERSION[label]
                )
                self.assertEqual(names["MET"], [])
                self.assertIn((3, "SingleMu"), names["Mu"])

    def test_real_titles_refused_with_another_version(self):
        for label, entry in REAL_TITLES.items():
            for version in {"v12", "v14", "v15"} - {NANO_VERSION[label]}:
                with self.subTest(label=label, version=version):
                    with self.assertRaisesRegex(RuntimeError, "differ"):
                        TriggerObjects.bit_names(
                            entry["title"],
                            self.table,
                            ["Ele", "Tau", "Photon"],
                            version,
                        )

    def test_bits_the_analyses_use(self):
        # Bits of today's triggers.yaml configurations: same name wherever the filter is the same.
        expected = {
            ("Ele", 1): "WPTight",
            ("Mu", 3): "SingleMu",
            ("Mu", 4): "DiMu",
            ("Mu", 5): "MuEle",
        }
        for label, entry in REAL_TITLES.items():
            names = TriggerObjects.bit_names(
                entry["title"], self.table, ["Ele", "Mu"], NANO_VERSION[label]
            )
            for (obj_type, bit), name in expected.items():
                with self.subTest(label=label, type=obj_type, bit=bit):
                    self.assertIn((bit, name), names[obj_type])
        hleprare = TriggerObjects.bit_names(
            REAL_TITLES["HLepRare_MC_2022EE"]["title"], self.table, ["Tau"], "v14"
        )["Tau"]
        v15 = TriggerObjects.bit_names(
            REAL_TITLES["v15_MC_2024"]["title"], self.table, ["Tau"], "v15"
        )["Tau"]
        for bit, name in [(3, "DeepTau"), (11, "DiTau"), (12, "ETau"), (13, "MuTau")]:
            self.assertIn((bit, name), hleprare)
            self.assertIn((bit, name), v15)

    def test_changed_selection_gets_a_new_name(self):
        # v12 "e-tau" is the HPS/DeepTau overlap filter alone; from v14 on it also accepts PNet.
        tau = self.table["Tau"]
        self.assertEqual(tau["v12"][8][:2], ("ETauPFTau", "e-tau"))
        self.assertEqual(tau["v14"][12][:2], ("ETau", "e-tau"))
        self.assertNotEqual(tau["v12"][8][2], tau["v14"][12][2])
        # v12 describes Photon bit 6 with the description of bit 5; its filter is EG175.
        photon = self.table["Photon"]["v12"]
        self.assertEqual(photon[5][:2], ("EG150HE", "hltEG150HEFilter"))
        self.assertEqual(photon[6][:2], ("EG175HE", "hltEG150HEFilter"))


class BitNames(unittest.TestCase):
    def test_names(self):
        self.assertEqual(
            TriggerObjects.bit_names(TITLE, TABLE, ["Ele", "Mu"], "vA"),
            {
                "Ele": [(0, "WPTight"), (1, "Unnamed"), (2, "DiEle")],
                "Mu": [(0, "TrkIsoVVL"), (3, "SingleMu"), (40, "High")],
            },
        )

    def test_type_without_bits(self):
        self.assertEqual(
            TriggerObjects.bit_names(TITLE, TABLE, ["MET"], "vA"), {"MET": []}
        )

    def test_unknown_version_raises(self):
        with self.assertRaisesRegex(RuntimeError, "no bit names for nano_version 'vC'"):
            TriggerObjects.bit_names(TITLE, TABLE, ["Mu"], "vC")

    def test_input_with_another_layout_raises(self):
        # A bit the table does not list for the version, and a bit it lists that the input lacks.
        with self.assertRaisesRegex(RuntimeError, "bit 40"):
            TriggerObjects.bit_names(TITLE, TABLE, ["Mu"], "vB")
        with self.assertRaisesRegex(RuntimeError, "bit 40"):
            TriggerObjects.bit_names(TITLE_V12, TABLE, ["Mu"], "vA")
        title = TITLE.replace(", 2 => 2e for Electron", " for Electron")
        with self.assertRaisesRegex(RuntimeError, "Ele.*bit 2"):
            TriggerObjects.bit_names(title, TABLE, ["Ele"], "vA")

    def test_changed_description_raises(self):
        title = TITLE.replace("0 => TrkIsoVVL", "0 => TrkIsoVL")
        with self.assertRaisesRegex(RuntimeError, "TrkIsoVL"):
            TriggerObjects.bit_names(title, TABLE, ["Mu"], "vA")

    def test_unknown_type_raises(self):
        with self.assertRaisesRegex(RuntimeError, "Electron"):
            TriggerObjects.bit_names(TITLE, TABLE, ["Electron"], "vA")


class Table(unittest.TestCase):
    def load(self, text):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write(text)
        try:
            return TriggerObjects.load_bit_names(f.name)
        finally:
            os.remove(f.name)

    def test_valid(self):
        self.assertEqual(
            self.load('Mu:\n  v1:\n    3: [ SingleMu, "1mu", "f3" ]\n'),
            {"Mu": {"v1": {3: ("SingleMu", "1mu", "f3")}}},
        )

    def test_invalid_name(self):
        for name in ["Single_Mu", "1Mu", "Single Mu", "true"]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(RuntimeError, "valid column name|expected"):
                    self.load(f'Mu:\n  v1:\n    3: [ {name}, "1mu", "f3" ]\n')

    def test_name_of_a_field(self):
        with self.assertRaisesRegex(RuntimeError, "field"):
            self.load('Mu:\n  v1:\n    3: [ pt, "1mu", "f3" ]\n')

    def test_unknown_type(self):
        with self.assertRaisesRegex(RuntimeError, "Muon"):
            self.load('Muon:\n  v1:\n    3: [ SingleMu, "1mu", "f3" ]\n')

    def test_one_name_for_two_bits_of_a_version(self):
        with self.assertRaisesRegex(RuntimeError, "names two bits"):
            self.load(
                'Mu:\n  v1:\n    3: [ SingleMu, "1mu", "f3" ]\n'
                '    4: [ SingleMu, "1mu b", "f4" ]\n'
            )

    def test_one_name_for_two_selections(self):
        with self.assertRaisesRegex(RuntimeError, "needs a new name"):
            self.load(
                'Mu:\n  v1:\n    3: [ SingleMu, "1mu", "f3" ]\n'
                '  v2:\n    3: [ SingleMu, "1mu", "f3 or pnet" ]\n'
            )

    def test_two_names_for_one_selection(self):
        with self.assertRaisesRegex(RuntimeError, "two names"):
            self.load(
                'Mu:\n  v1:\n    3: [ SingleMu, "1mu", "f3" ]\n'
                '  v2:\n    5: [ IsoMu, "1mu iso", "f3" ]\n'
            )


class Config(unittest.TestCase):
    def test_default_fields(self):
        self.assertEqual(
            TriggerObjects.trigger_object_config({"types": ["Mu"]}),
            (["Mu"], ["pt", "eta", "phi"]),
        )

    def test_errors(self):
        for cfg, message in [
            (["Mu"], "mapping"),
            ({"types": []}, "empty"),
            ({"types": ["Muon"]}, "Muon"),
            ({"types": ["Mu"], "fields": ["pt", "eta", "mass"]}, "mass"),
            ({"types": ["Mu"], "fields": ["pt", "eta"]}, "phi"),
            ({"types": ["Mu"], "bits": ["SingleMu"]}, "bits"),
        ]:
            with self.subTest(cfg=cfg):
                with self.assertRaisesRegex(RuntimeError, message):
                    TriggerObjects.trigger_object_config(cfg)

    def test_shift_invariant_pattern(self):
        import re

        pattern = TriggerObjects.shift_invariant_pattern(["Ele", "Mu"])
        self.assertTrue(re.search(pattern, "TrigObjEle_WPTight"))
        self.assertTrue(re.search(pattern, "TrigObjMu_pt"))
        self.assertFalse(re.search(pattern, "TrigObjMuX_pt"))
        self.assertFalse(re.search(pattern, "Muon_pt"))


@pytest.mark.needs_root
class Columns(unittest.TestCase):
    # Four trigger objects per event: electron, muon, muon, jet.
    IDS = "ROOT::RVec<unsigned short>{11, 13, 13, 1}"
    PT = "ROOT::RVecF{30.f, 20.f, 25.f, 50.f}"
    ETA = "ROOT::RVecF{0.1f, 0.2f, 0.3f, 0.4f}"
    PHI = "ROOT::RVecF{1.f, 2.f, 3.f, 4.f}"

    def columns(self, filter_bits_type, bits, title=TITLE, nano_version="vA"):
        import ROOT

        df = ROOT.RDataFrame(1)
        df = df.Define("TrigObj_id", self.IDS)
        df = df.Define("TrigObj_pt", self.PT)
        df = df.Define("TrigObj_eta", self.ETA)
        df = df.Define("TrigObj_phi", self.PHI)
        values = ", ".join(f"static_cast<{filter_bits_type}>({b})" for b in bits)
        df = df.Define(
            "TrigObj_filterBits", f"ROOT::RVec<{filter_bits_type}>{{{values}}}"
        )
        df, columns = TriggerObjects.define_trigger_objects(
            df, title, {"types": ["Ele", "Mu", "Tau"]}, nano_version, table=TABLE
        )
        arrays = df.AsNumpy(columns)
        return columns, {name: list(arrays[name][0]) for name in columns}

    def test_columns_v12(self):
        # Int_t: bit 31 set makes the value negative; bits below it still read correctly.
        columns, values = self.columns(
            "int",
            ["0b101", "0b1001 | (1u << 31)", "1", "-1"],
            title=TITLE_V12,
            nano_version="vB",
        )
        self.assertEqual(
            columns,
            [
                "TrigObjEle_pt",
                "TrigObjEle_eta",
                "TrigObjEle_phi",
                "TrigObjEle_WPTight",
                "TrigObjEle_Unnamed",
                "TrigObjEle_DiEle",
                "TrigObjMu_pt",
                "TrigObjMu_eta",
                "TrigObjMu_phi",
                "TrigObjMu_TrkIsoVVL",
                "TrigObjMu_SingleMu",
                "TrigObjTau_pt",
                "TrigObjTau_eta",
                "TrigObjTau_phi",
            ],
        )
        self.assertEqual(values["TrigObjEle_pt"], [30.0])
        self.assertEqual(values["TrigObjEle_WPTight"], [True])
        self.assertEqual(values["TrigObjEle_Unnamed"], [False])
        self.assertEqual(values["TrigObjEle_DiEle"], [True])
        self.assertEqual(values["TrigObjMu_pt"], [20.0, 25.0])
        self.assertEqual(values["TrigObjMu_phi"], [2.0, 3.0])
        self.assertEqual(values["TrigObjMu_TrkIsoVVL"], [True, True])
        self.assertEqual(values["TrigObjMu_SingleMu"], [True, False])
        self.assertEqual(values["TrigObjTau_pt"], [])

    def test_columns_high_bits(self):
        _, values = self.columns(
            "unsigned long long", ["0", "(1ull << 40) | 8ull", "1ull << 40", "0"]
        )
        self.assertEqual(values["TrigObjMu_High"], [True, True])
        self.assertEqual(values["TrigObjMu_SingleMu"], [True, False])
        self.assertEqual(values["TrigObjMu_TrkIsoVVL"], [False, False])
        self.assertEqual(values["TrigObjEle_WPTight"], [False])

    def test_bit_beyond_the_type_raises(self):
        # A sign-extended Int_t would read bit 40 of a negative value as set.
        with self.assertRaises(Exception) as raised:
            self.columns("int", ["0", "-1", "-1", "0"])
        self.assertIn("does not fit", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
