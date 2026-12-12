"""Pruning of the GenPart collection stored in the anaTuple, with CMSSW-style keep/drop rules.

Configured by `anaTuple.gen_particles` in the analysis's global.yaml, a list of rules applied in
order (the rules of CMSSW's GenParticlePruner):

    anaTuple:
      gen_particles:
        - "drop *"
        - "++keep abs(GenPart_pdgId) == 11 || abs(GenPart_pdgId) == 13"   # and every ancestor
        - "keep++ abs(GenPart_pdgId) == 15"                               # and every descendant
        - "keep GenPart_isHardProcess"

    keep / drop <selection>   the particles the selection accepts
    +keep, +drop              ... and their mothers (one generation)
    ++keep, ++drop            ... and all their ancestors
    keep+, drop+              ... and their daughters (one generation)
    keep++, drop++            ... and all their descendants

A selection is "*" or a C++ expression on the GenPart columns, evaluated for all particles at once
(RVec), e.g. `abs(GenPart_pdgId) == 5 && GenPart_fromHardProcess`. The bits of
GenPart_statusFlags are available as boolean columns GenPart_<flag> (STATUS_FLAGS). The mother
index of a kept particle points to its nearest kept ancestor. A stored index into GenPart of another
collection (`<X>_genPartIdx`, `<X>_genPartIdxMother`, e.g. Electron_genPartIdx) points to the same
particle in the pruned collection, or is -1 if that particle is dropped. The pruning applies to the stored
columns only: everything the production computes from GenPart sees the full collection. MC only.
"""

import os
import re

FLAF_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# NanoAOD GenPart_statusFlags bits.
STATUS_FLAGS = [
    "isPrompt",
    "isDecayedLeptonHadron",
    "isTauDecayProduct",
    "isPromptTauDecayProduct",
    "isDirectTauDecayProduct",
    "isDirectPromptTauDecayProduct",
    "isDirectHadronDecayProduct",
    "isHardProcess",
    "fromHardProcess",
    "isHardProcessTauDecayProduct",
    "isDirectHardProcessTauDecayProduct",
    "fromHardProcessBeforeFSR",
    "isFirstCopy",
    "isLastCopy",
    "isLastCopyBeforeFSR",
]
EXTEND = {("", ""): 0, ("+", ""): 1, ("++", ""): 2, ("", "+"): 3, ("", "++"): 4}
RULE = re.compile(r"^\s*(\+{0,2})(keep|drop)(\+{0,2})\s+(.+?)\s*$")
PREFIX = "__genPruning"
# The tau match index points into GenPart, or into GenVisTau for a tau matched to a visible tau only,
# with the same genPartFlav 5 in both cases (CMSSW_14_0_9 PhysicsTools/NanoAOD/plugins/
# CandMCMatchTableProducer.cc:119-122, 188-189): it cannot follow the pruning.
UNREMAPPABLE_INDEX_COLUMNS = ("Tau_genPartIdx", "boostedTau_genPartIdx")


def parse_rules(rules):
    """[(keep, extend, selection)] of the rule strings."""
    if not isinstance(rules, list) or not rules:
        raise RuntimeError(
            "anaTuple.gen_particles must be a non-empty list of keep/drop rules."
        )
    parsed = []
    for rule in rules:
        match = RULE.match(str(rule))
        if match is None:
            raise RuntimeError(
                f"Cannot parse the gen_particles rule {rule!r}: expected "
                "'[+|++]keep|drop[+|++] <selection>'."
            )
        before, action, after, selection = match.groups()
        if (before, after) not in EXTEND:
            raise RuntimeError(
                f"gen_particles rule {rule!r}: extend to mothers or to daughters, not both."
            )
        parsed.append((action == "keep", EXTEND[(before, after)], selection))
    return parsed


def is_index_column(column):
    """A column of another collection that indexes GenPart."""
    return not column.startswith("GenPart_") and re.search(
        r"_genPartIdx(Mother)?$", column
    )


def affected_columns(columns):
    """The columns prune() changes: GenPart's own, and the indices into GenPart."""
    return [c for c in columns if c.startswith("GenPart_") or is_index_column(c)]


def prune(df, rules, columns):
    """df with the GenPart `columns` reduced to the particles the rules keep, and the index
    `columns` of other collections (is_index_column) pointing into the reduced collection.
    """
    import ROOT

    parsed = parse_rules(rules)
    if not hasattr(ROOT, "gen_pruning"):
        header = os.path.join(FLAF_DIR, "include", "GenParticlePruning.h")
        if not ROOT.gInterpreter.Declare(f'#include "{header}"'):
            raise RuntimeError(f"Failed to include {header}")
    for bit, flag in enumerate(STATUS_FLAGS):
        if not df.HasColumn(f"GenPart_{flag}"):
            df = df.Define(
                f"GenPart_{flag}", f"(GenPart_statusFlags & {1 << bit}) != 0"
            )
    selections = []
    for n, (_, _, selection) in enumerate(parsed):
        name = f"{PREFIX}_selection_{n}"
        expression = (
            "ROOT::RVec<bool>(GenPart_pdgId.size(), true)"
            if selection == "*"
            else f"auto s = ({selection}); return ROOT::RVec<bool>(s.begin(), s.end());"
        )
        df = df.Define(name, expression)
        selections.append(name)
    keep = ", ".join("1" if k else "0" for k, _, _ in parsed)
    extend = ", ".join(str(e) for _, e, _ in parsed)
    kept = f"{PREFIX}_kept"
    df = df.Define(
        kept,
        f"gen_pruning::KeptIndices(GenPart_genPartIdxMother,"
        f" std::vector<ROOT::RVec<bool>>{{{', '.join(selections)}}},"
        f" std::vector<int>{{{keep}}}, std::vector<int>{{{extend}}})",
    )
    # Taken before any GenPart column is replaced below.
    n_gen = f"{PREFIX}_n_gen"
    df = df.Define(n_gen, "GenPart_pdgId.size()")
    for column in columns:
        if column in UNREMAPPABLE_INDEX_COLUMNS:
            collection = column.split("_")[0]
            raise RuntimeError(
                f"{column} indexes GenPart or GenVisTau depending on the match, so it cannot "
                f"follow the GenPart pruning: store {collection}_genPartFlav (and GenVisTau) "
                "instead."
            )
        if column == "GenPart_genPartIdxMother":
            expression = f"gen_pruning::RemapMothers(GenPart_genPartIdxMother, {kept})"
        elif column.startswith("GenPart_"):
            expression = f"gen_pruning::TakeKept({column}, {kept}, {n_gen})"
        elif is_index_column(column):
            expression = f"gen_pruning::RemapIndices({column}, {kept}, {n_gen})"
        else:
            raise RuntimeError(
                f"{column} is neither a GenPart column nor an index into it."
            )
        df = df.Redefine(column, expression)
    return df
