#!/usr/bin/env python3
"""Common/GenParticlePruning.py and include/GenParticlePruning.h: CMSSW-style keep/drop pruning of
GenPart with the mother indices remapped to the nearest kept ancestor.

The C++ rule application is compared with a plain-Python reference of the same semantics on
random trees and rule sets; explicit cases pin each rule form; prune() is run end to end on an
RDataFrame.

Needs ROOT: run inside an analysis environment (source env.sh).
"""

import os
import random
import sys
import unittest

import pytest

pytestmark = pytest.mark.needs_root

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

import ROOT

from FLAF.Common.GenParticlePruning import parse_rules, prune

ROOT.gROOT.SetBatch(True)
ROOT.gInterpreter.Declare(f'#include "{flaf_repo}/include/GenParticlePruning.h"')


def reference(mothers, rules):
    """Kept indices: rules (keep, extend, selected indices) applied in order."""
    n = len(mothers)
    daughters = [[d for d in range(n) if mothers[d] == i] for i in range(n)]
    kept = [False] * n
    for keep, extend, selected in rules:
        for i in selected:
            kept[i] = keep
            if extend in (1, 2):
                m = mothers[i]
                while m >= 0:
                    kept[m] = keep
                    if extend == 1:
                        break
                    m = mothers[m]
            elif extend in (3, 4):
                stack = list(daughters[i])
                while stack:
                    d = stack.pop()
                    kept[d] = keep
                    if extend == 4:
                        stack.extend(daughters[d])
    return [i for i in range(n) if kept[i]]


def reference_mothers(mothers, kept):
    new = {old: k for k, old in enumerate(kept)}
    result = []
    for old in kept:
        m = mothers[old]
        while m >= 0 and m not in new:
            m = mothers[m]
        result.append(new[m] if m >= 0 else -1)
    return result


def cpp_kept(mothers, rules):
    selections = ROOT.std.vector["ROOT::RVec<bool>"]()
    for _, _, selected in rules:
        sel = ROOT.RVec["bool"](len(mothers), False)
        for i in selected:
            sel[i] = True
        selections.push_back(sel)
    keep = ROOT.std.vector["int"]([1 if k else 0 for k, _, _ in rules])
    extend = ROOT.std.vector["int"]([e for _, e, _ in rules])
    mother_vec = ROOT.RVec["short"](mothers)
    kept = ROOT.gen_pruning.KeptIndices["short"](mother_vec, selections, keep, extend)
    remapped = ROOT.gen_pruning.RemapMothers["short"](mother_vec, kept)
    return list(kept), list(remapped)


# 0 proton-like root, 1 its child, 2 and 3 children of 1, 4 child of 3, 5 another root, 6 child of 4
MOTHERS = [-1, 0, 1, 1, 3, -1, 4]


class Rules(unittest.TestCase):
    def check(self, rules, expected_kept, expected_mothers=None):
        kept, mothers = cpp_kept(MOTHERS, rules)
        self.assertEqual(kept, expected_kept)
        if expected_mothers is not None:
            self.assertEqual(mothers, expected_mothers)

    def test_keep_one(self):
        self.check([(True, 0, [3])], [3], [-1])

    def test_ancestors(self):
        self.check([(True, 2, [4])], [0, 1, 3, 4], [-1, 0, 1, 2])

    def test_mothers_one_generation(self):
        self.check([(True, 1, [4])], [3, 4], [-1, 0])

    def test_descendants(self):
        self.check([(True, 4, [1])], [1, 2, 3, 4, 6], [-1, 0, 0, 2, 3])

    def test_daughters_one_generation(self):
        self.check([(True, 3, [1])], [1, 2, 3], [-1, 0, 0])

    def test_later_rule_wins(self):
        # keep everything, then drop 3 and its descendants: 6 is remapped past 4 and 3 to nothing
        self.check([(True, 0, range(7)), (False, 4, [3])], [0, 1, 2, 5], [-1, 0, 1, -1])

    def test_remap_to_nearest_kept_ancestor(self):
        self.check([(True, 0, [0, 6])], [0, 6], [-1, 0])

    def test_random_trees_against_reference(self):
        rng = random.Random(12345)
        for _ in range(300):
            n = rng.randint(1, 40)
            mothers = [-1] + [rng.randint(-1, i - 1) for i in range(1, n)]
            rules = [
                (
                    rng.random() < 0.6,
                    rng.randint(0, 4),
                    [i for i in range(n) if rng.random() < 0.15],
                )
                for _ in range(rng.randint(1, 5))
            ]
            kept, remapped = cpp_kept(mothers, rules)
            expected = reference(mothers, rules)
            self.assertEqual(kept, expected, (mothers, rules))
            self.assertEqual(remapped, reference_mothers(mothers, expected))


class Parse(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(
            parse_rules(
                [
                    "drop *",
                    "++keep abs(GenPart_pdgId) == 11",
                    "keep+ x",
                    "+drop y",
                    "keep++ z",
                ]
            ),
            [
                (False, 0, "*"),
                (True, 2, "abs(GenPart_pdgId) == 11"),
                (True, 3, "x"),
                (False, 1, "y"),
                (True, 4, "z"),
            ],
        )

    def test_errors(self):
        for rules in [[], "keep *", ["save *"], ["+keep+ x"], ["keep"]]:
            with self.subTest(rules=rules):
                with self.assertRaises(RuntimeError):
                    parse_rules(rules)


class Prune(unittest.TestCase):
    def test_dataframe(self):
        # pdgIds: 2212, 6, 24, 5, 13, 21, 22; mothers as MOTHERS; isLastCopy (bit 13) on 4 and 6
        df = ROOT.RDataFrame(1)
        df = df.Define("GenPart_pdgId", "ROOT::RVecI{2212, 6, 24, 5, 13, 21, 22}")
        df = df.Define(
            "GenPart_genPartIdxMother", "ROOT::RVec<short>{-1, 0, 1, 1, 3, -1, 4}"
        )
        df = df.Define("GenPart_pt", "ROOT::RVecF{0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f}")
        df = df.Define(
            "GenPart_statusFlags",
            "ROOT::RVec<unsigned short>{0, 0, 0, 0, 8192, 0, 8192}",
        )
        # Electron 0 points to the muon (kept), electron 1 to the gluon (dropped), electron 2 to nothing.
        df = df.Define("Electron_genPartIdx", "ROOT::RVec<short>{4, 5, -1}")
        columns = [
            "GenPart_pdgId",
            "GenPart_genPartIdxMother",
            "GenPart_pt",
            "Electron_genPartIdx",
        ]
        df = prune(
            df,
            ["drop *", "++keep abs(GenPart_pdgId) == 13", "keep GenPart_isLastCopy"],
            columns,
        )
        values = df.AsNumpy(columns)
        self.assertEqual(list(values["GenPart_pdgId"][0]), [2212, 6, 5, 13, 22])
        self.assertEqual(list(values["GenPart_genPartIdxMother"][0]), [-1, 0, 1, 2, 3])
        self.assertEqual(list(values["GenPart_pt"][0]), [0.0, 1.0, 3.0, 4.0, 6.0])
        self.assertEqual(list(values["Electron_genPartIdx"][0]), [3, -1, -1])

    def gen_df(self):
        df = ROOT.RDataFrame(1)
        df = df.Define("GenPart_pdgId", "ROOT::RVecI{2212, 6, 24}")
        df = df.Define("GenPart_genPartIdxMother", "ROOT::RVec<short>{-1, 0, 1}")
        return df.Define("GenPart_statusFlags", "ROOT::RVec<unsigned short>{0, 0, 0}")

    def test_tau_index_refused(self):
        # A tau index can point into GenVisTau: remapping it as a GenPart index would be silent.
        for column in ["Tau_genPartIdx", "boostedTau_genPartIdx"]:
            with self.subTest(column=column):
                df = self.gen_df().Define(column, "ROOT::RVec<short>{0}")
                with self.assertRaisesRegex(
                    RuntimeError, f"{column} indexes GenPart or GenVisTau"
                ):
                    prune(df, ["keep *"], ["GenPart_pdgId", column])

    def test_column_of_another_size_refused(self):
        df = self.gen_df().Define("GenPart_extra", "ROOT::RVecF{1.f, 2.f}")
        df = prune(df, ["keep *"], ["GenPart_pdgId", "GenPart_extra"])
        with self.assertRaisesRegex(Exception, "a GenPart column has another size"):
            df.AsNumpy(["GenPart_extra"])

    def test_descendant_cycle_refused(self):
        with self.assertRaisesRegex(Exception, "form a cycle"):
            cpp_kept([1, 0], [(True, 4, [0])])

    def test_affected_columns(self):
        from FLAF.Common.GenParticlePruning import affected_columns

        self.assertEqual(
            affected_columns(
                [
                    "GenPart_pt",
                    "Electron_genPartIdx",
                    "Electron_pt",
                    "Jet_genJetIdx",
                    "GenVisTau_genPartIdxMother",
                ]
            ),
            ["GenPart_pt", "Electron_genPartIdx", "GenVisTau_genPartIdxMother"],
        )


if __name__ == "__main__":
    unittest.main()
