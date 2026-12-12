#!/usr/bin/env python3
"""Closure check of kinematic variations computed downstream (FLAF kinematic_variations).

Whether an anaTuple keeps every event and object a computed variation could select cannot be
seen by code. This check runs HistTupleProducer twice on one anaTuple file that stores the
variations: once reading them from the file, once computing the given sources, and compares the
two histTuples tree by tree and column by column, by FullEventId.

The stored trees keep their shifts with an 8-bit mantissa, so values agree within about 0.4 %
of the shift, and an event can cross a cut boundary. Differences beyond that mean missing
information or a selection at production that is too tight for the computed sources.

    python3 FLAF/run_tools/check_variation_closure.py --era Run3_2022EE --dataset TTto2L2Nu \\
        --inFile anaTuple_0.root --compute JES_Total,JER --workDir closure \\
        [--cacheFiles name:file,...] [--aggregatedCacheFiles name:file,...] [--user-custom file]

Exits 1 if a tree differs beyond the tolerances; the report is in <workDir>/closure.json.
"""

import argparse
import json
import os
import subprocess
import sys

import awkward as ak
import numpy as np
import uproot
import yaml


def compare_trees(arrays_a, arrays_b, rtol, atol):
    """Differences between two histTuple trees, as {"only_a", "only_b", "columns": {column:
    {"n_differ", "max_abs"}}} over the events both keep, matched by FullEventId."""
    ids_a = np.asarray(arrays_a["FullEventId"])
    ids_b = np.asarray(arrays_b["FullEventId"])
    common, index_a, index_b = np.intersect1d(ids_a, ids_b, return_indices=True)
    result = {
        "n_a": len(ids_a),
        "n_b": len(ids_b),
        "only_a": int(len(ids_a) - len(common)),
        "only_b": int(len(ids_b) - len(common)),
        "columns": {},
    }
    for column in sorted(set(arrays_a.fields) & set(arrays_b.fields)):
        if column == "FullEventId":
            continue
        a = arrays_a[column][index_a]
        b = arrays_b[column][index_b]
        if a.ndim > 1:
            counts_a = ak.num(a)
            counts_b = ak.num(b)
            differ = np.asarray(counts_a != counts_b)
            same_length = ~differ
            flat_a = np.asarray(ak.flatten(a[same_length]), dtype=float)
            flat_b = np.asarray(ak.flatten(b[same_length]), dtype=float)
            element_differ = ~np.isclose(
                flat_a, flat_b, rtol=rtol, atol=atol, equal_nan=True
            )
            rows = np.repeat(
                np.nonzero(same_length)[0], np.asarray(counts_a[same_length])
            )
            differ[np.unique(rows[element_differ])] = True
            max_abs = float(np.max(np.abs(flat_a - flat_b), initial=0.0))
        else:
            values_a = np.asarray(a, dtype=float)
            values_b = np.asarray(b, dtype=float)
            differ = ~np.isclose(
                values_a, values_b, rtol=rtol, atol=atol, equal_nan=True
            )
            max_abs = float(np.max(np.abs(values_a - values_b), initial=0.0))
        n_differ = int(np.count_nonzero(differ))
        if n_differ:
            result["columns"][column] = {"n_differ": n_differ, "max_abs": max_abs}
    only = sorted(set(arrays_a.fields) ^ set(arrays_b.fields))
    if only:
        result["columns_in_one_only"] = only
    return result


def compare_histtuples(file_a, file_b, rtol, atol, max_event_fraction):
    """{tree: comparison} and whether every tree passes: the same trees and columns, at most
    max_event_fraction of the events kept by one only or differing in a column."""
    report = {}
    passed = True
    with uproot.open(file_a) as fa, uproot.open(file_b) as fb:
        trees_a = set(fa.keys(cycle=False, filter_classname="TTree"))
        trees_b = set(fb.keys(cycle=False, filter_classname="TTree"))
        for file_name, trees in [(file_a, trees_a), (file_b, trees_b)]:
            if not trees:
                raise RuntimeError(f"{file_name} has no TTree to compare.")
        if trees_a != trees_b:
            report["trees_in_one_only"] = sorted(trees_a ^ trees_b)
            passed = False
        for tree in sorted(trees_a & trees_b):
            comparison = compare_trees(fa[tree].arrays(), fb[tree].arrays(), rtol, atol)
            n = max(comparison["n_a"], comparison["n_b"], 1)
            worst = max(
                [comparison["only_a"], comparison["only_b"]]
                + [c["n_differ"] for c in comparison["columns"].values()]
            )
            comparison["passed"] = (
                worst <= max_event_fraction * n
                and "columns_in_one_only" not in comparison
            )
            passed = passed and comparison["passed"]
            report[tree] = comparison
    return report, passed


def computing_corrections(corrections):
    """The corrections block with the kinematic corrections also applied at the stages that
    compute variations (KinematicVariations.check_kinematic_corrections)."""
    from Corrections.Corrections import Corrections
    from FLAF.Common.KinematicVariations import DOWNSTREAM_STAGES, correction_stages

    result = {}
    for name, params in corrections.items():
        if name in Corrections.kinematic_corrections:
            stages = correction_stages(params)
            stages += [s for s in DOWNSTREAM_STAGES if s not in stages]
            params = {k: v for k, v in params.items() if k not in ("stage", "stages")}
            params["stages"] = stages
        result[name] = params
    return result


def run_histtuple(args, compute, out_file, user_custom):
    flaf_path = os.environ["FLAF_PATH"]
    cmd = [
        "python3",
        os.path.join(flaf_path, "Analysis", "HistTupleProducer.py"),
        "--era",
        args.era,
        "--inFile",
        args.inFile,
        "--outFile",
        out_file,
        "--dataset",
        args.dataset,
        "--histTupleDef",
        args.histTupleDef,
        "--compute_unc_variations",
        "True",
        "--LAWrunVersion",
        args.LAWrunVersion,
        "--user-custom",
        user_custom,
        "--nThreads",
        str(args.nThreads),
    ]
    for option in ["cacheFiles", "aggregatedCacheFiles", "channels", "nEvents"]:
        value = getattr(args, option)
        if value is not None:
            cmd.extend([f"--{option}", str(value)])
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--era", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--inFile", required=True)
    parser.add_argument("--compute", required=True, help="comma-separated sources")
    parser.add_argument("--workDir", required=True)
    parser.add_argument("--histTupleDef", default=None)
    parser.add_argument("--cacheFiles", default=None)
    parser.add_argument("--aggregatedCacheFiles", default=None)
    parser.add_argument("--channels", default=None)
    parser.add_argument("--nEvents", type=int, default=None)
    parser.add_argument("--user-custom", dest="user_custom", default=None)
    parser.add_argument("--LAWrunVersion", default="closure")
    parser.add_argument("--nThreads", type=int, default=1)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--max-event-fraction", type=float, default=1e-3)
    args = parser.parse_args()
    # HistTupleProducer resolves a relative --user-custom under ANALYSIS_PATH.
    args.workDir = os.path.abspath(args.workDir)
    args.inFile = os.path.abspath(args.inFile)
    if args.user_custom:
        args.user_custom = os.path.abspath(args.user_custom)

    sys.path.append(os.path.dirname(os.environ["ANALYSIS_PATH"]))
    from FLAF.Common.Setup import Setup

    setup = Setup(
        os.environ["ANALYSIS_PATH"],
        args.era,
        args.LAWrunVersion,
        user_custom_file=args.user_custom,
    )
    if args.histTupleDef is None:
        args.histTupleDef = os.path.join(
            os.environ["ANALYSIS_PATH"], setup.global_params["histTupleDef"]
        )
    block = dict(setup.global_params.get("kinematic_variations") or {})
    sources = args.compute.split(",")

    os.makedirs(args.workDir, exist_ok=True)
    base_custom = ""
    if args.user_custom:
        with open(args.user_custom) as f:
            base_custom = f.read() + "\n"
    outputs = {}
    for label, compute in [("stored", []), ("computed", sources)]:
        custom_file = os.path.join(args.workDir, f"user_custom_{label}.yaml")
        with open(custom_file, "w") as f:
            f.write(base_custom)
            custom = {"kinematic_variations": dict(block, compute=compute)}
            if compute:
                custom["corrections"] = computing_corrections(
                    setup.global_params.get("corrections") or {}
                )
            yaml.safe_dump(custom, f)
        outputs[label] = os.path.join(args.workDir, f"histTuple_{label}.root")
        run_histtuple(args, compute, outputs[label], custom_file)

    report, passed = compare_histtuples(
        outputs["stored"],
        outputs["computed"],
        args.rtol,
        args.atol,
        args.max_event_fraction,
    )
    report_file = os.path.join(args.workDir, "closure.json")
    with open(report_file, "w") as f:
        json.dump({"compute": sources, "passed": passed, "trees": report}, f, indent=1)
    for tree, comparison in report.items():
        if isinstance(comparison, dict):
            status = "ok" if comparison["passed"] else "DIFFERS"
            print(
                f"{tree}: {status}; events only stored {comparison['only_a']}, only computed "
                f"{comparison['only_b']}; differing columns {len(comparison['columns'])}"
            )
    print(f"closure {'passed' if passed else 'FAILED'}; report {report_file}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
