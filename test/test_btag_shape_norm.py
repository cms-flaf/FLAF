#!/usr/bin/env python3
"""Normalisation factors of the b-tag shape SF with a dynamic top bin (Analysis/BtagShapeNorm.py).

The summed caches are built here from explicit event weights, so the sums of squares are exact
and every expected factor can be written down by hand.
"""

import os
import sys
import unittest

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

from FLAF.Analysis import BtagShapeNorm as bsn  # noqa: E402

GROUPS = ["eMu", "muMu"]
NJ = range(2, 9)
BINS = [f"{g}_{n}" for g in GROUPS for n in NJ]
CFG = {"guard": [1.0 / 3.0, 3.0], "min_neff_ratio": 0.25, "min_cap": 3}


def dense(n_events=400, sf=1.1, sf_spread=0.05):
    """(w0, SF) pairs of a well populated cell: positive weights, SF close to `sf`."""
    return [(1.0, sf + sf_spread * ((i % 7) - 3) / 3.0) for i in range(n_events)]


def tree_sums(cells, systs=("Central", "hfUp")):
    """Summed cache of one tree. cells: {bin: [(w0, SF), ...]}; SF_syst = SF * (1 + 0.02 k)."""
    out = {}
    for b in BINS:
        events = cells.get(b, [])
        out[f"weight_total_{b}"] = sum(w * sf for w, sf in events)
        out[f"weight_noSF_{b}"] = sum(w for w, _ in events)
        out[f"weight_noSF2_{b}"] = sum(w * w for w, _ in events)
        for k, syst in enumerate(systs):
            w1 = [w * sf * (1 + 0.02 * k) for w, sf in events]
            out[f"weight_withSF_{syst}_{b}"] = sum(w1)
            out[f"weight_withSF2_{syst}_{b}"] = sum(x * x for x in w1)
    return out


def all_dense():
    return {b: dense() for b in BINS}


class TestNoConfig(unittest.TestCase):
    def test_plain_per_cell_factors(self):
        cells = all_dense()
        cells["eMu_8"] = [
            (1.0, 1.0),
            (-1.0, 1.5),
        ]  # S1 = -0.5, S0 = 0 -> f = 0 (kept as is)
        agg = {"Central": tree_sums(cells)}
        res = bsn.compute_norm_factors(agg, BINS)
        self.assertNotIn(bsn.DYNAMIC_CAP_KEY, res)
        for b in BINS:
            for syst in ("Central", "hfUp"):
                s0 = agg["Central"][f"weight_noSF_{b}"]
                s1 = agg["Central"][f"weight_withSF_{syst}_{b}"]
                self.assertEqual(res["Central"][f"norm_{syst}_{b}"], s0 / s1)

    def test_false_disables_the_cap(self):
        cells = all_dense()
        cells["eMu_8"] = [(1.0, 1.0), (-1.0, 1.5)]
        agg = {"Central": tree_sums(cells)}
        self.assertEqual(
            bsn.compute_norm_factors(agg, BINS, False),
            bsn.compute_norm_factors(agg, BINS),
        )

    def test_non_mapping_config_is_an_error(self):
        agg = {"Central": tree_sums(all_dense())}
        for cfg in (True, "yes", 1, [0.3, 3.0]):
            with self.assertRaisesRegex(ValueError, "dynamic_cap must be a mapping"):
                bsn.compute_norm_factors(agg, BINS, cfg)

    def test_zero_denominator_gives_one(self):
        agg = {"Central": tree_sums({})}
        res = bsn.compute_norm_factors(agg, BINS)
        self.assertEqual(res["Central"]["norm_Central_eMu_8"], 1)


class TestDynamicCap(unittest.TestCase):
    def test_dense_sample_is_bit_identical_to_plain(self):
        agg = {
            "Central": tree_sums(all_dense()),
            "JES_Total_Up": tree_sums(all_dense(), ("Central",)),
        }
        plain = bsn.compute_norm_factors(agg, BINS)
        dyn = bsn.compute_norm_factors(agg, BINS, CFG)
        for g in GROUPS:
            rec = dyn[bsn.DYNAMIC_CAP_KEY]["groups"][g]
            self.assertEqual((rec["cap"], rec["fallback"]), (8, False))
        for t in plain:
            self.assertEqual(plain[t], dyn[t])

    def test_cancelling_top_cell_is_merged(self):
        cells = all_dense()
        # nearly cancelling NLO weights in >= 8 jets: S0 = 1, S1 = 0.002 -> f = 500
        cells["muMu_8"] = [(1.0, 1.0), (1.0, 1.0), (-1.0, 1.998)]
        agg = {"Central": tree_sums(cells)}
        res = bsn.compute_norm_factors(agg, BINS, CFG)
        rec = res[bsn.DYNAMIC_CAP_KEY]["groups"]["muMu"]
        self.assertEqual(rec["cap"], 7)
        self.assertIn("muMu_8", " ".join(rec["reason"]))
        c = agg["Central"]
        s0 = c["weight_noSF_muMu_7"] + c["weight_noSF_muMu_8"]
        s1 = c["weight_withSF_Central_muMu_7"] + c["weight_withSF_Central_muMu_8"]
        self.assertEqual(res["Central"]["norm_Central_muMu_7"], s0 / s1)
        self.assertEqual(res["Central"]["norm_Central_muMu_8"], s0 / s1)
        # the other group and the cells below the cap are untouched
        plain = bsn.compute_norm_factors(agg, BINS)
        self.assertEqual(res[bsn.DYNAMIC_CAP_KEY]["groups"]["eMu"]["cap"], 8)
        for n in range(2, 7):
            self.assertEqual(
                res["Central"][f"norm_hfUp_muMu_{n}"],
                plain["Central"][f"norm_hfUp_muMu_{n}"],
            )

    def test_one_cap_for_all_trees(self):
        good = all_dense()
        bad = all_dense()
        # only the shifted tree is bad: a cancelling 7-jet cell and an empty >= 8 cell, so
        # merging 7..8 does not help there and the cap goes to 6
        bad["eMu_7"] = [(1.0, 1.0), (-1.0, 1.9)]
        bad["eMu_8"] = []
        agg = {"Central": tree_sums(good), "JES_Total_Up": tree_sums(bad, ("Central",))}
        res = bsn.compute_norm_factors(agg, BINS, CFG)
        self.assertEqual(res[bsn.DYNAMIC_CAP_KEY]["groups"]["eMu"]["cap"], 6)
        # the nominal tree uses the same merged cell 6..8 although its own cells were fine
        c = agg["Central"]
        s0 = sum(c[f"weight_noSF_eMu_{n}"] for n in (6, 7, 8))
        s1 = sum(c[f"weight_withSF_hfUp_eMu_{n}"] for n in (6, 7, 8))
        self.assertAlmostEqual(res["Central"]["norm_hfUp_eMu_8"], s0 / s1, places=12)

    def test_precision_loss_without_range_failure(self):
        cells = all_dense()
        # f = 1 exactly, but S1 is carried by one event: N_eff(S1)/N_eff(S0) = 0.1 << 0.25
        cells["eMu_8"] = [(1.0, 0.0)] * 9 + [(1.0, 10.0)]
        agg = {"Central": tree_sums(cells, ("Central",))}
        self.assertEqual(
            bsn.compute_norm_factors(agg, BINS)["Central"]["norm_Central_eMu_8"], 1.0
        )
        res = bsn.compute_norm_factors(agg, BINS, CFG)
        rec = res[bsn.DYNAMIC_CAP_KEY]["groups"]["eMu"]
        self.assertEqual(rec["cap"], 7)
        self.assertIn("N_eff", " ".join(rec["reason"]))
        # without the precision criterion the cell is kept
        res_guard = bsn.compute_norm_factors(
            agg, BINS, {"guard": [1.0 / 3.0, 3.0], "min_cap": 3}
        )
        self.assertEqual(res_guard[bsn.DYNAMIC_CAP_KEY]["groups"]["eMu"]["cap"], 8)

    def test_empty_cells_pass(self):
        cells = all_dense()
        del cells["eMu_7"], cells["eMu_8"]
        res = bsn.compute_norm_factors({"Central": tree_sums(cells)}, BINS, CFG)
        self.assertEqual(res[bsn.DYNAMIC_CAP_KEY]["groups"]["eMu"]["cap"], 8)
        self.assertEqual(res["Central"]["norm_Central_eMu_8"], 1)

    def test_fallback_merges_the_whole_group(self):
        cells = all_dense()
        cells["muMu_3"] = [
            (1.0, 1.0),
            (-1.0, 1.99),
        ]  # at the floor, and its merge stays bad
        cells["muMu_4"] = []
        cells["muMu_5"] = []
        cells["muMu_6"] = []
        cells["muMu_7"] = []
        cells["muMu_8"] = []
        cells["muMu_2"] = dense(4000)
        agg = {"Central": tree_sums(cells)}
        res = bsn.compute_norm_factors(agg, BINS, CFG)
        rec = res[bsn.DYNAMIC_CAP_KEY]["groups"]["muMu"]
        self.assertEqual((rec["cap"], rec["fallback"]), (2, True))
        c = agg["Central"]
        s0 = sum(c[f"weight_noSF_muMu_{n}"] for n in NJ)
        s1 = sum(c[f"weight_withSF_Central_muMu_{n}"] for n in NJ)
        for n in NJ:
            self.assertAlmostEqual(
                res["Central"][f"norm_Central_muMu_{n}"], s0 / s1, places=12
            )

    def test_cell_below_floor_does_not_drag_the_cap(self):
        cells = all_dense()
        cells["eMu_2"] = [
            (1.0, 1.0),
            (-1.0, 1.99),
        ]  # below min_cap = 3: cannot be fixed
        res = bsn.compute_norm_factors({"Central": tree_sums(cells)}, BINS, CFG)
        rec = res[bsn.DYNAMIC_CAP_KEY]["groups"]["eMu"]
        self.assertEqual((rec["cap"], rec["fallback"]), (8, False))
        self.assertTrue(any("eMu_2" in u for u in rec["unfixable"]))

    def test_missing_squares_is_an_error(self):
        agg = {"Central": tree_sums(all_dense())}
        old_style = {k: v for k, v in agg["Central"].items() if "SF2_" not in k}
        with self.assertRaises(KeyError) as ctx:
            bsn.compute_norm_factors({"Central": old_style}, BINS, CFG)
        self.assertIn("produced again", str(ctx.exception))
        # the range guard alone works on the old caches
        res = bsn.compute_norm_factors(
            {"Central": old_style}, BINS, {"guard": [0.5, 2.0]}
        )
        self.assertIn(bsn.DYNAMIC_CAP_KEY, res)

    def test_bin_names_are_checked(self):
        with self.assertRaises(ValueError):
            bsn.parse_bins(["eMu_2", "eMu_4"])
        with self.assertRaises(ValueError):
            bsn.parse_bins(["eMu_two"])
        with self.assertRaises(ValueError):
            bsn.DynamicCapConfig({"guard": [2.0, 3.0]})
        with self.assertRaises(ValueError):
            bsn.DynamicCapConfig({"min_neff": 0.25})


class SplitCategories(unittest.TestCase):
    """Cells group x category x n: the yield of each category is kept."""

    SPEC = {
        "variable": "ncentralJet",
        "range": [2, 5],
        "groups": {"eE": "ch == 11", "muMu": "ch == 22", "e": "ch == 1"},
        "categories": {"boosted": "b", "resolved": "!b"},
    }
    CFG = dict(CFG, pool_groups=[["eE", "muMu"]])
    BAD = [(1.0, 1.0), (1.0, 1.0), (-1.0, 1.998)]  # S0 = 1, S1 = 0.002

    def run_split(self, changes, cfg=None):
        bins = list(bsn.expand_bins(self.SPEC))
        cells = {b: dense(sf=1.3 if "boosted" in b else 0.9) for b in bins}
        cells.update(changes)
        tree = {}
        for b in bins:
            for syst, k in (("Central", 1.0), ("hfUp", 1.02)):
                w1 = [w * sf * k for w, sf in cells[b]]
                tree[f"weight_withSF_{syst}_{b}"] = sum(w1)
                tree[f"weight_withSF2_{syst}_{b}"] = sum(x * x for x in w1)
            tree[f"weight_noSF_{b}"] = sum(w for w, _ in cells[b])
            tree[f"weight_noSF2_{b}"] = sum(w * w for w, _ in cells[b])
        res = bsn.compute_norm_factors(
            {"Central": tree}, bins, cfg or self.CFG, layout=bsn.split_layout(self.SPEC)
        )
        return tree, res["Central"], res[bsn.DYNAMIC_CAP_KEY]["groups"], res

    def yields(self, tree, factors, groups, category, syst="Central"):
        names = [f"{g}_{category}_{n}" for g in groups for n in range(2, 6)]
        before = sum(tree[f"weight_noSF_{b}"] for b in names)
        after = sum(
            tree[f"weight_withSF_{syst}_{b}"] * factors[f"norm_{syst}_{b}"]
            for b in names
        )
        return before, after

    def assertKept(self, tree, factors, groups, category):
        for syst in ("Central", "hfUp"):
            before, after = self.yields(tree, factors, groups, category, syst)
            self.assertAlmostEqual(after / before, 1.0, places=10)

    def test_each_category_keeps_its_yield(self):
        tree, f, rec, res = self.run_split({})
        for g in self.SPEC["groups"]:
            for c in self.SPEC["categories"]:
                self.assertEqual(rec[f"{g}_{c}"]["step"], "own")
                self.assertKept(tree, f, [g], c)
        self.assertEqual(bsn.describe_merging(res), [])

    def test_top_then_low_cells_merge(self):
        tree, f, rec, res = self.run_split({"e_boosted_5": self.BAD})
        self.assertEqual(rec["e_boosted"]["cells"], [[2], [3], [4, 5]])
        self.assertKept(tree, f, ["e"], "boosted")
        # below min_cap: merged upwards, not left with a bad factor
        tree, f, rec, res = self.run_split({"e_boosted_2": self.BAD})
        self.assertEqual(rec["e_boosted"]["cells"], [[2, 3], [4], [5]])
        self.assertKept(tree, f, ["e"], "boosted")
        self.assertEqual(len(bsn.describe_merging(res)), 1)

    def test_pool_keeps_the_category_yield_of_the_pool(self):
        bad = {f"muMu_boosted_{n}": [] for n in range(2, 6)}
        bad["muMu_boosted_4"] = self.BAD
        tree, f, rec, _ = self.run_split(bad)
        self.assertEqual(rec["muMu_boosted"]["step"], "pool")
        self.assertEqual(rec["eE_boosted"]["step"], "pool")
        self.assertKept(tree, f, ["eE", "muMu"], "boosted")
        self.assertEqual(
            f["norm_Central_muMu_boosted_4"], f["norm_Central_eE_boosted_4"]
        )
        # nothing else moves
        self.assertEqual(rec["muMu_resolved"]["step"], "own")
        self.assertKept(tree, f, ["muMu"], "resolved")
        self.assertKept(tree, f, ["e"], "boosted")

    def test_shared_when_the_pool_fails(self):
        bad = {f"{g}_boosted_{n}": [] for g in ("eE", "muMu") for n in range(2, 6)}
        bad["muMu_boosted_4"] = self.BAD
        tree, f, rec, _ = self.run_split(bad)
        self.assertEqual(rec["muMu_boosted"]["step"], "shared")
        self.assertEqual(rec["eE_boosted"]["step"], "own")  # empty, nothing to fix
        self.assertEqual(rec["muMu_resolved"]["step"], "own")
        self.assertKept(tree, f, ["muMu"], "resolved")
        self.assertTrue(1.0 < f["norm_Central_muMu_boosted_4"] < 1.2)

    def test_none_when_everything_fails(self):
        bad = {f"e_{c}_{n}": [] for c in ("boosted", "resolved") for n in range(2, 6)}
        bad["e_boosted_4"] = self.BAD
        _, f, rec, _ = self.run_split(bad)
        self.assertEqual(rec["e_boosted"]["step"], "none")
        self.assertEqual(f["norm_Central_e_boosted_4"], 1.0)
        self.assertEqual(f["norm_hfUp_e_boosted_4"], 1.0)

    def test_config_errors(self):
        for pools in ([["eE", "tau"]], [["eE", "muMu"], ["eE", "e"]]):
            with self.assertRaises(ValueError):
                self.run_split({}, dict(CFG, pool_groups=pools))
        with self.assertRaises(ValueError):  # pool_groups without categories
            bsn.compute_norm_factors(
                {"Central": tree_sums(all_dense())}, BINS, self.CFG
            )

    def test_partitions(self):
        entries = [(n, [f"x_{n}"]) for n in range(2, 6)]
        got = [[[n for n, _ in c] for c in p] for p in bsn._partitions(entries, 3)]
        self.assertEqual(got[0], [[2], [3], [4], [5]])
        self.assertEqual(got[1:3], [[[2], [3], [4, 5]], [[2, 3], [4], [5]]])
        self.assertEqual(got[-1], [[2, 3, 4, 5]])
        for p in got:
            self.assertEqual([n for c in p for n in c], [2, 3, 4, 5])


class ExpandBins(unittest.TestCase):
    COMPACT = {
        "variable": "ncentralJet",
        "range": [2, 4],
        "groups": {"e": "channelId == 1", "mu": "channelId == 2"},
    }

    def test_compact_form(self):
        self.assertEqual(
            bsn.expand_bins(self.COMPACT),
            {
                "e_2": "(channelId == 1) && ncentralJet == 2",
                "e_3": "(channelId == 1) && ncentralJet == 3",
                "e_4": "(channelId == 1) && ncentralJet >= 4",
                "mu_2": "(channelId == 2) && ncentralJet == 2",
                "mu_3": "(channelId == 2) && ncentralJet == 3",
                "mu_4": "(channelId == 2) && ncentralJet >= 4",
            },
        )
        # the order is group by group, as the dynamic cap and the caches expect
        self.assertEqual(
            list(bsn.expand_bins(self.COMPACT)),
            ["e_2", "e_3", "e_4", "mu_2", "mu_3", "mu_4"],
        )
        # and the names are what the dynamic cap needs
        groups = bsn.parse_bins(list(bsn.expand_bins(self.COMPACT)))
        self.assertEqual(sorted(groups), ["e", "mu"])

    def test_cut_with_or_keeps_to_its_group(self):
        spec = {
            "variable": "ncentralJet",
            "range": [2, 3],
            "groups": {"l": "channelId == 1 || channelId == 2"},
        }
        self.assertEqual(
            bsn.expand_bins(spec),
            {
                "l_2": "(channelId == 1 || channelId == 2) && ncentralJet == 2",
                "l_3": "(channelId == 1 || channelId == 2) && ncentralJet >= 3",
            },
        )

    def test_categories(self):
        spec = dict(self.COMPACT, categories={"boosted": "a || b", "resolved": "!a"})
        cells = bsn.expand_bins(spec)
        self.assertEqual(len(cells), 12)
        self.assertEqual(
            cells["e_boosted_4"], "(channelId == 1) && (a || b) && ncentralJet >= 4"
        )
        self.assertEqual(bsn.split_layout(spec), (["e", "mu"], ["boosted", "resolved"]))
        self.assertIsNone(bsn.split_layout(self.COMPACT))
        self.assertIsNone(bsn.split_layout({"a": "x == 1"}))
        for categories in ({}, None, {"boosted": 1}):
            with self.assertRaises(ValueError):
                bsn.expand_bins(dict(self.COMPACT, categories=categories))

    def test_explicit_form_is_kept(self):
        explicit = {"a": "x == 1", "b": "x == 2"}
        self.assertEqual(bsn.expand_bins(explicit), explicit)

    def test_bad_specs(self):
        bad = [
            {},
            {"a": 1},
            dict(self.COMPACT, extra=1),
            dict(self.COMPACT, range=[4, 2]),
            dict(self.COMPACT, range=[2.0, 4]),
            dict(self.COMPACT, range=[2]),
            dict(self.COMPACT, variable=""),
            dict(self.COMPACT, groups={}),
            dict(self.COMPACT, groups={"e": ""}),
        ]
        for spec in bad:
            with self.assertRaises(ValueError, msg=str(spec)):
                bsn.expand_bins(spec)


if __name__ == "__main__":
    unittest.main()
