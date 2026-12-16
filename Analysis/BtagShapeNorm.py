"""Normalisation factors of the b-tag shape SF, with a dynamic top bin.

The b-tag shape SF changes the yield, so the yield is restored per cell (e.g. channel x number
of jets) with f = S0 / S1, where S0 = sum(w0) is the yield without any b-tag shape SF and
S1 = sum(w0 * SF_syst) the yield with the SF of the variation. With negative weights, S1 can
nearly cancel in a sparsely populated cell, and f then explodes or flips sign
(cms-flaf/HH_bbWW#218).

With `dynamic_cap` in the producer config, the bins of every group (e.g. channel) are numbered
`<group>_<n>`, consecutive in n, the last one being the inclusive top bin (e.g. ncentralJet >= 8).
The top bin of each group is lowered, merging the top cells into one, until every cell of the
group passes, in every tree and every b-tag variation of the sample:

- the cell is empty (S0 = S1 = 0), or
- the factor is inside `guard` = [lo, hi], and
- the normalised cell keeps at least `min_neff_ratio` of the MC statistical precision of the
  unnormalised one, N_eff(S1) / N_eff(S0) >= min_neff_ratio, with N_eff = (sum w)^2 / sum(w^2).
  After the normalisation the cell yield is S0 whatever f is; what a cancelling S1 costs is
  precision, as the normalised weights then have the effective count of S1.

One top bin per group serves all trees and variations, so that up/down differences never come
from different cell boundaries. The cap does not go below `min_cap`. A cell below `min_cap` that
fails on its own cannot be fixed by merging the top and is ignored when choosing the cap. If no
cap down to `min_cap` passes, the whole group gets one factor (all its bins merged). A cell whose
factor is still outside `guard` after this gets the factor 1 in all trees and variations
(`factor_one` in the record). A cell that only fails the precision check keeps its factor.

The factor of a merged cell is written under every original key, so the consumer of the factors
needs no change. Cells that are not merged get exactly the factor of the plain per-cell
normalisation.

This module is plain Python (no numpy, no ROOT), so that it can be unit-tested anywhere.
"""

import re

WITH_SF_PREFIX = "weight_withSF_"
DYNAMIC_CAP_KEY = "_dynamic_cap"
_BIN_RE = re.compile(r"^(?P<group>.+)_(?P<n>\d+)$")
_COMPACT_KEYS = {"variable", "range", "groups"}


def expand_bins(spec):
    """The cells of the normalisation, {bin_name: cut}, from the `bins` entry of the producer.

    Two forms are accepted:

    - explicit, {bin_name: cut}, returned as it is;
    - compact, the cells of every group in a range of an integer variable:

          bins:
            variable: ncentralJet
            range: [ 2, 8 ]        # the last value is inclusive upwards (>= 8)
            groups:
              e: "channelId == static_cast<int>(Channel::e)"
              mu: "channelId == static_cast<int>(Channel::mu)"

      which gives e_2: "(<e cut>) && ncentralJet == 2", ..., e_8: "(<e cut>) && ncentralJet >= 8",
      then the same for mu, in the order of `groups`. These are the `<group>_<n>` names that
      `dynamic_cap` needs.
    """
    if not isinstance(spec, dict) or not spec:
        raise ValueError(f"bins must be a non-empty mapping, got {spec!r}")
    if not isinstance(spec.get("groups"), dict):
        bad = {k: v for k, v in spec.items() if not isinstance(v, str)}
        if bad:
            raise ValueError(
                f"bins: explicit cells must map a name to a cut string, got {bad}"
            )
        return dict(spec)
    if set(spec) != _COMPACT_KEYS:
        raise ValueError(
            f"bins: the compact form needs exactly the keys {sorted(_COMPACT_KEYS)}, "
            f"got {sorted(spec)}"
        )
    var, rng, groups = spec["variable"], spec["range"], spec["groups"]
    if not isinstance(var, str) or not var:
        raise ValueError(f"bins: variable must be a column name, got {var!r}")
    if (
        not isinstance(rng, (list, tuple))
        or len(rng) != 2
        or not all(isinstance(x, int) and not isinstance(x, bool) for x in rng)
        or rng[0] >= rng[1]
    ):
        raise ValueError(
            f"bins: range must be [first, last] integers, first < last, got {rng!r}"
        )
    if not groups:
        raise ValueError("bins: groups must not be empty")
    first, last = rng
    cells = {}
    for group, cut in groups.items():
        if not isinstance(cut, str) or not cut:
            raise ValueError(
                f"bins: the cut of group '{group}' must be a string, got {cut!r}"
            )
        for n in range(first, last + 1):
            op = ">=" if n == last else "=="
            # the cut is parenthesised, so that a cut with || keeps to its group
            cells[f"{group}_{n}"] = f"({cut}) && {var} {op} {n}"
    return cells


class DynamicCapConfig:
    def __init__(self, cfg):
        unknown = set(cfg) - {"guard", "min_neff_ratio", "min_cap"}
        if unknown:
            raise ValueError(f"dynamic_cap: unknown keys {sorted(unknown)}")
        guard = cfg.get("guard", [1.0 / 3.0, 3.0])
        if len(guard) != 2 or not 0 < guard[0] < 1 < guard[1]:
            raise ValueError(
                f"dynamic_cap: guard must be [lo, hi] with 0 < lo < 1 < hi, got {guard}"
            )
        self.lo, self.hi = float(guard[0]), float(guard[1])
        self.min_neff_ratio = cfg.get("min_neff_ratio")
        if self.min_neff_ratio is not None:
            self.min_neff_ratio = float(self.min_neff_ratio)
        self.min_cap = int(cfg["min_cap"]) if "min_cap" in cfg else None

    def as_dict(self):
        return {
            "guard": [self.lo, self.hi],
            "min_neff_ratio": self.min_neff_ratio,
            "min_cap": self.min_cap,
        }


def parse_bins(bin_names):
    """{group: [(n, bin_name), ...]} sorted by n; n must be consecutive within a group."""
    groups = {}
    for name in bin_names:
        m = _BIN_RE.match(name)
        if not m:
            raise ValueError(
                f"dynamic_cap needs bins named <group>_<n> (e.g. eMu_8), got '{name}'"
            )
        groups.setdefault(m.group("group"), []).append((int(m.group("n")), name))
    for group, entries in groups.items():
        entries.sort()
        ns = [n for n, _ in entries]
        if ns != list(range(ns[0], ns[0] + len(ns))):
            raise ValueError(
                f"dynamic_cap: bins of group '{group}' are not consecutive: {ns}"
            )
    return groups


def variations(tree_sums):
    return sorted(
        {
            k[len(WITH_SF_PREFIX) :].split("_")[0]
            for k in tree_sums
            if k.startswith(WITH_SF_PREFIX)
        }
    )


def factor(s0, s1):
    return s0 / s1 if s1 != 0 else 1


def _sum(values):
    # left to right from the first value, so that a single cell gives back its own sum exactly
    total = values[0]
    for v in values[1:]:
        total += v
    return total


def _cell_sums(tree_sums, syst, bin_names, need_squares):
    s0 = _sum([tree_sums[f"weight_noSF_{b}"] for b in bin_names])
    s1 = _sum([tree_sums[f"{WITH_SF_PREFIX}{syst}_{b}"] for b in bin_names])
    if not need_squares:
        return s0, s1, None, None
    try:
        s0sq = _sum([tree_sums[f"weight_noSF2_{b}"] for b in bin_names])
        s1sq = _sum([tree_sums[f"weight_withSF2_{syst}_{b}"] for b in bin_names])
    except KeyError as e:
        raise KeyError(
            f"dynamic_cap with min_neff_ratio needs the sums of squared weights ({e.args[0]} is "
            "missing): the per-file caches predate them and have to be produced again"
        ) from None
    return s0, s1, s0sq, s1sq


def cell_failure(s0, s1, s0sq, s1sq, cfg):
    """None if the cell passes, else the reason it fails."""
    if s0 == 0 and s1 == 0:
        return None
    if s1 == 0:
        return "S1 = 0"
    f = s0 / s1
    if not cfg.lo <= f <= cfg.hi:
        return f"f = {f:.4g}"
    if cfg.min_neff_ratio is not None:
        neff0 = s0 * s0 / s0sq if s0sq > 0 else 0.0
        neff1 = s1 * s1 / s1sq if s1sq > 0 else 0.0
        ratio = neff1 / neff0 if neff0 > 0 else 0.0
        if ratio < cfg.min_neff_ratio:
            return f"N_eff(S1)/N_eff(S0) = {ratio:.3g} (f = {f:.4g})"
    return None


def _cells_at_cap(entries, cap):
    """[(label, [bin names], n_low)] for one group with the top bin at `cap`."""
    cells = [(name, [name], n) for n, name in entries if n < cap]
    top = [name for n, name in entries if n >= cap]
    cells.append((f"{top[0]}..{top[-1]}" if len(top) > 1 else top[0], top, cap))
    return cells


def _failures(agg, entries, cap, cfg):
    need_squares = cfg.min_neff_ratio is not None
    out = []
    for tree, tree_sums in agg.items():
        for syst in variations(tree_sums):
            for label, names, n_low in _cells_at_cap(entries, cap):
                sums = _cell_sums(tree_sums, syst, names, need_squares)
                reason = cell_failure(*sums, cfg)
                if reason is not None:
                    out.append(
                        (tree, syst, label, len(names) == 1 and n_low < cap, reason)
                    )
    return out


def choose_cap(agg, entries, cfg):
    """Top bin of one group: returns (cap, record) with cap = the n of the merged top bin."""
    ns = [n for n, _ in entries]
    n_max = ns[-1]
    floor = max(cfg.min_cap if cfg.min_cap is not None else ns[0], ns[0])
    fails = {
        cap: _failures(agg, entries, cap, cfg) for cap in range(n_max, floor - 1, -1)
    }
    # single cells below the floor that fail on their own: no cap can fix them
    unfixable = {(t, s, lab) for (t, s, lab, single, _) in fails[floor] if single}

    def fixable(fl):
        return [x for x in fl if (x[0], x[1], x[2]) not in unfixable]

    def describe(fl):
        return [f"{t}/{s}/{lab}: {r}" for (t, s, lab, _, r) in fl]

    record = {"n_max": n_max, "unfixable": sorted("/".join(u) for u in unfixable)}
    for cap in range(n_max, floor - 1, -1):
        if not fixable(fails[cap]):
            record.update(cap=cap, fallback=False)
            if cap < n_max:
                record["reason"] = describe(fixable(fails[cap + 1]))
            return cap, record
    # nothing passes down to the floor: one factor for the whole group
    cap = ns[0]
    record.update(cap=cap, fallback=True, reason=describe(fixable(fails[floor])))
    inclusive = _failures(agg, entries, cap, cfg)
    if inclusive:
        record["inclusive_still_fails"] = describe(inclusive)
    return cap, record


def compute_norm_factors(agg, bin_names, dynamic_cap_cfg=None):
    """Factors {tree: {norm_<syst>_<bin>: f}} from the summed caches `agg` {tree: {key: sum}}.

    Without `dynamic_cap_cfg` (None or False), every bin gets its own factor. With it, the top bin of every group
    is chosen as described in the module docstring, and the chosen caps are recorded under the
    top-level key `_dynamic_cap` (which is not a tree, so the consumers never look it up).
    """
    if dynamic_cap_cfg is None or dynamic_cap_cfg is False:
        caps, groups, records = None, None, None
    else:
        if not isinstance(dynamic_cap_cfg, dict):
            raise ValueError(
                "dynamic_cap must be a mapping (guard, min_neff_ratio, min_cap), or absent or "
                f"false to disable it, got {dynamic_cap_cfg!r}"
            )
        cfg = DynamicCapConfig(dynamic_cap_cfg)
        groups = parse_bins(bin_names)
        guard_only = DynamicCapConfig({"guard": [cfg.lo, cfg.hi]})
        caps, records = {}, {}
        for group, entries in groups.items():
            caps[group], records[group] = choose_cap(agg, entries, cfg)
            failures = _failures(agg, entries, caps[group], guard_only)
            records[group]["factor_one"] = sorted(
                {label for _, _, label, _, _ in failures}
            )

    result = {}
    for tree, tree_sums in agg.items():
        result[tree] = {}
        for syst in variations(tree_sums):
            if caps is None:
                for b in bin_names:
                    s0, s1 = (
                        tree_sums[f"weight_noSF_{b}"],
                        tree_sums[f"{WITH_SF_PREFIX}{syst}_{b}"],
                    )
                    result[tree][f"norm_{syst}_{b}"] = factor(s0, s1)
                continue
            for group, entries in groups.items():
                for label, names, _ in _cells_at_cap(entries, caps[group]):
                    s0, s1, _, _ = _cell_sums(tree_sums, syst, names, False)
                    f = 1 if label in records[group]["factor_one"] else factor(s0, s1)
                    for b in names:
                        result[tree][f"norm_{syst}_{b}"] = f
    if records is not None:
        result[DYNAMIC_CAP_KEY] = {"settings": cfg.as_dict(), "groups": records}
    return result
