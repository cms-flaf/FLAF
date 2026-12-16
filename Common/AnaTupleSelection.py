"""Helpers for the preselection an analysis applies at AnaTuple production (`anaTuple.selection`
in its global.yaml). The block belongs to the analysis, whose AnaProd code applies the cuts;
these helpers give the cuts of a sample and the OR of the active triggers.

    anaTuple:
      selection:
        cuts:
          object_counts: "nMuonLoose >= 2"
          active_triggers: true
        apply:                   # the first rule that matches the sample gives its cuts
          - match: { process_group: signals }
            cuts: []
          - match: { process_group: [ data, backgrounds ] }
            cuts: [ object_counts, active_triggers ]

A rule matches a sample if every key of `match` does: `process_group` (data, signals,
backgrounds), `process` (process name) or `dataset` (dataset name; shell-style patterns allowed).
A value is one name or a list of names. A sample that matches no rule is an error.
"""

import fnmatch

MATCH_KEYS = ("process_group", "process", "dataset")


def _names(value):
    return [value] if isinstance(value, str) else list(value)


def check_selection(selection):
    if not isinstance(selection, dict):
        raise RuntimeError("anaTuple.selection must be a mapping.")
    for key in ["cuts", "apply"]:
        if key not in selection:
            raise RuntimeError(f"anaTuple.selection has no '{key}'.")
    cuts = selection["cuts"]
    if not isinstance(cuts, dict):
        raise RuntimeError("anaTuple.selection.cuts must be a mapping of named cuts.")
    rules = selection["apply"]
    if not isinstance(rules, list) or not rules:
        raise RuntimeError(
            "anaTuple.selection.apply must be a non-empty list of rules."
        )
    for n, rule in enumerate(rules):
        where = f"anaTuple.selection.apply[{n}]"
        if not isinstance(rule, dict) or set(rule) != {"match", "cuts"}:
            raise RuntimeError(
                f"{where}: a rule has exactly the keys 'match' and 'cuts'."
            )
        match = rule["match"]
        if not isinstance(match, dict) or not match:
            raise RuntimeError(f"{where}.match must be a non-empty mapping.")
        unknown = sorted(set(match) - set(MATCH_KEYS))
        if unknown:
            raise RuntimeError(
                f"{where}.match: unknown keys {unknown}; known: {list(MATCH_KEYS)}."
            )
        unknown_cuts = sorted(set(rule["cuts"]) - set(cuts))
        if unknown_cuts:
            raise RuntimeError(
                f"{where}.cuts: {unknown_cuts} are not defined in anaTuple.selection.cuts."
            )


def selection_cuts(selection, dataset_name, dataset_cfg):
    """Names of the cuts that apply to a dataset: those of the first rule that matches it.
    dataset_cfg is the dataset's entry of Setup.datasets (process_name, process_group); data
    datasets match process_group `data`."""
    check_selection(selection)
    sample = {
        "process_group": dataset_cfg["process_group"],
        "process": dataset_cfg["process_name"],
        "dataset": dataset_name,
    }
    for rule in selection["apply"]:
        if all(
            (
                any(fnmatch.fnmatchcase(sample[key], name) for name in _names(value))
                if key == "dataset"
                else sample[key] in _names(value)
            )
            for key, value in rule["match"].items()
        ):
            return list(rule["cuts"])
    raise RuntimeError(
        f"No rule of anaTuple.selection.apply matches dataset {dataset_name} (process "
        f"{sample['process']}, process_group {sample['process_group']})."
    )


def active_trigger_paths(global_params, trigger_dict, is_data):
    """The HLT paths of the active triggers: the triggers of every channel of the `triggers`
    block of global.yaml, mapped to their paths by triggers.yaml (`path`, or `path_data` /
    `path_MC`)."""
    active = sorted(
        {name for names in global_params["triggers"].values() for name in names}
    )
    paths = set()
    for name in active:
        if name not in trigger_dict:
            raise RuntimeError(
                f"Active trigger '{name}' is not defined in triggers.yaml."
            )
        entry = trigger_dict[name]
        key = "path" if "path" in entry else ("path_data" if is_data else "path_MC")
        paths.update(entry[key])
    return sorted(paths)


def define_active_trigger_or(df, paths, is_data, column):
    """Define `column` as the OR of the HLT paths. A path missing from a data file did not
    exist in its runs and counts as false (as in Common/triggerSel.py); a path missing from an
    MC file is an error."""
    for path in paths:
        if not df.HasColumn(path):
            if not is_data:
                raise RuntimeError(f"HLT path {path} is not in the input.")
            df = df.Define(path, "false")
    return df.Define(column, " || ".join(f"({path})" for path in paths) or "false")
