import time
import os
import sys
import ROOT

if __name__ == "__main__":
    sys.path.append(os.environ["ANALYSIS_PATH"])

import FLAF.Common.Utilities as Utilities
import FLAF.Common.HistBooking as HistBooking
import FLAF.Common.KinematicVariations as Variations
from FLAF.Common.Setup import Setup
from FLAF.RunKit.run_tools import hadd_parallel

from FLAF.Common.HistHelper import findBinEntry
from Corrections.CorrectionsCore import getScales, central
from Corrections.Corrections import Corrections

import FLAF.Common.triggerSel as Triggers
import FLAF.Common.BaselineSelection as Baseline

import inspect

# ROOT.EnableImplicitMT(1)
ROOT.EnableThreadSafety()


def DefineBinnedColumn(hist_cfg_dict, var):
    var_entry = findBinEntry(hist_cfg_dict, var)
    x_bins = hist_cfg_dict[var_entry]["x_bins"]
    func_name = f"get_{var}_bin"
    axis_definition = ""

    if isinstance(x_bins, list):
        edges = x_bins
        n_bins = len(edges) - 1
        edges_cpp = "{" + ",".join(map(str, edges)) + "}"
        axis_definition = f"static const double bins[] = {edges_cpp}; static const TAxis axis({n_bins}, bins);"
    else:
        n_bins, bin_range = x_bins.split("|")
        start, stop = bin_range.split(":")
        axis_definition = f"static const TAxis axis({n_bins}, {start}, {stop});"

    ROOT.gInterpreter.Declare(f"""
        #include "ROOT/RVec.hxx"
        #include "TAxis.h"

        int {func_name}(double x) {{
            {axis_definition}
            return axis.FindFixBin(x) - 1;
        }}

        template<typename T>
        ROOT::VecOps::RVec<int> {func_name}(ROOT::VecOps::RVec<T> xvec) {{
            {axis_definition}
            ROOT::VecOps::RVec<int> out(xvec.size());
            for (size_t i = 0; i < xvec.size(); ++i) {{
                out[i] = axis.FindFixBin(xvec[i]) - 1;
            }}
            return out;
        }}
        """)


def createHistTuple(
    *,
    setup,
    dataset_name,
    inFileName,
    cacheFileNames,
    aggregatedCacheNames,
    snapshotOptions,
    range,
    evtIds,
    histTupleDef,
    isData,
    workingDir,
    nThreads=1,
):
    treeName = setup.global_params.get("treeName", "Events")
    unc_cfg_dict = setup.weights_config
    hist_cfg_dict = setup.hists
    stage = "HistTuple"
    variations = Variations.KinematicVariations(setup.global_params, unc_cfg_dict)
    isData = dataset_name == "data"
    scale_uncertainties = set()
    if setup.global_params["compute_unc_variations"]:
        scale_uncertainties.update(unc_cfg_dict["shape"].keys())
    all_variations = [
        (unc_source, unc_scale)
        for unc_source in [central] + list(scale_uncertainties)
        for unc_scale in getScales(unc_source)
    ]
    computed = [v for v in all_variations if variations.is_computed(v[0])]
    stored = [v for v in all_variations if not variations.is_computed(v[0])]
    Variations.check_kinematic_corrections(variations, setup.global_params, stage)
    corrections = Utilities.CreateCorrections(
        setup,
        dataset_name,
        stage=stage,
        aggregated_caches=aggregatedCacheNames,
    )
    histTupleDef.Initialize()
    histTupleDef.analysis_setup(setup)

    # the flavour's variables plus those the booking plugin needs for its cuts (required_columns)
    binned_variables = HistBooking.histtuple_binned_vars(setup)
    fullres_variables = HistBooking.histtuple_fullres_vars(setup)

    norm_uncertainties = set()
    if setup.global_params["compute_rel_weights"]:
        norm_uncertainties.update(unc_cfg_dict["norm"].keys())
    print("Norm uncertainties to consider:", norm_uncertainties)
    print("Scale uncertainties to consider:", scale_uncertainties)

    print("Defining binnings for variables")
    flatten_vars = binned_variables

    for var in flatten_vars:
        DefineBinnedColumn(hist_cfg_dict, var)

    if isData and not variations.is_computed(central):
        record = Variations.read_record(inFileName)
        if record is not None and record.get("bad_met_filter_waived"):
            raise RuntimeError(
                f"{inFileName} was produced for a Central computed downstream: its data bad-MET "
                f"filter (runs {record['bad_met_filter_waived']}) was left to that computation. "
                "List Central in kinematic_variations.compute, or produce new anaTuples."
            )
    if isData and variations.is_computed(central):
        # The bad-MET runs production let pass must be the ones filtered here.
        record = Variations.read_record(inFileName)
        waived = record.get("bad_met_filter_waived") if record else None
        configured = (
            setup.global_params.get("badMET_flag_runs")
            if "MET_flags" in setup.global_params
            else None
        )
        if waived and list(waived) != list(configured or []):
            raise RuntimeError(
                f"{inFileName} was produced with the bad-MET runs {waived} left to this stage, "
                f"the configuration here gives {configured}: restore badMET_flag_runs, or "
                "produce new anaTuples."
            )
    interface = None
    if computed:
        Variations.check_object_dependent_corrections(setup.global_params, stage)
        interface = variations.interface_module()
        if stored:
            # Values computed here and values taken from the file go into one histogram set.
            Variations.check_record(
                Variations.read_record(inFileName),
                corrections.kinematicRecord(),
                inFileName,
            )
        # One event loop for every variation; a range cannot run multithreaded.
        snapshotOptions.fLazy = True
        if nThreads > 1 and range is None:
            ROOT.EnableImplicitMT(nThreads)

    def tree_name(unc_source, unc_scale):
        return (
            treeName if unc_source == central else f"Events__{unc_source}__{unc_scale}"
        )

    snaps = []
    tmp_fileNames = []
    unfilled_counts = []
    foreign_count = None

    def apply_event_selection(df):
        if range is not None:
            df = df.Range(range)
        if evtIds and len(evtIds) > 0:
            df = df.Filter(
                f"static const std::set<ULong64_t> evts = {{ {evtIds} }}; return evts.count(event) > 0;"
            )
        return df

    def book(df, unc_source, unc_scale, computed_here=False):
        """Today's HistTuple body for one variation, from the dataframe that describes it to
        its lazy or immediate snapshot."""
        isCentral = unc_source == central
        fullTreeName = tree_name(unc_source, unc_scale)
        getDfw_kwargs = {}
        signature = inspect.signature(histTupleDef.GetDfw)
        if "stage" in signature.parameters:
            getDfw_kwargs["stage"] = stage
        dfw = histTupleDef.GetDfw(
            df, setup, dataset_name, corrections=corrections, **getDfw_kwargs
        )
        dfw.corrections = corrections
        for var in fullres_variables:
            dfw.colToSave.append(var)

        selection_tags = setup.global_params.get("histTuple_selectors", [])
        selection_flags = []
        for tag_name in selection_tags:
            if not tag_name in setup.global_params:
                raise RuntimeError(f"HistTuple Selector {tag_name} doesn't exist!")
            tags = setup.global_params[tag_name]
            tag_flags = tags if isinstance(tags, list) else list(tags.keys())
            if len(tag_flags) > 0:
                tag_flags_str = "(" + " || ".join(tag_flags) + ")"
                selection_flags.append(tag_flags_str)
        if len(selection_flags) > 0:
            selection_str = " && ".join(selection_flags)
            dfw.df = dfw.df.Filter(selection_str, "events of interest")

        iter_descs = [
            {"source": unc_source, "scale": unc_scale, "weight": "weight_Central"}
        ]
        if isCentral:
            for unc_source_norm in norm_uncertainties:
                for unc_scale_norm in getScales(unc_source_norm):
                    iter_descs.append(
                        {
                            "source": unc_source_norm,
                            "scale": unc_scale_norm,
                            "weight": f"weight_{unc_source_norm}_{unc_scale_norm}",
                        }
                    )
        for desc in iter_descs:
            print(f"Defining the final weight for {desc['source']} {desc['scale']}")
            histTupleDef.DefineWeightForHistograms(
                dfw=dfw,
                isData=isData,
                uncName=desc["source"],
                uncScale=desc["scale"],
                unc_cfg_dict=unc_cfg_dict,
                hist_cfg_dict=hist_cfg_dict,
                global_params=setup.global_params,
                final_weight_name=desc["weight"],
                df_is_central=isCentral,
                corrections=corrections,
            )
            dfw.colToSave.append(desc["weight"])

        # A selected event must have a cache row its producer computed: AnalysisCacheProducer
        # gives the others FullEventId UNFILLED_EVENT_ID (a cache made for another selection).
        for cacheName in cacheFileNames:
            alias = (
                Utilities.VariationCacheAlias(cacheName, unc_source, unc_scale)
                if computed_here
                else cacheName
            )
            unfilled_counts.append(
                (
                    f"{cacheFileNames[cacheName]}:{fullTreeName}",
                    dfw.df.Filter(f"{alias}.FullEventId != FullEventId").Count(),
                )
            )

        print("Defining binned columns")
        for var in flatten_vars:
            dfw.df = dfw.df.Define(f"{var}_bin", f"get_{var}_bin({var})")
            dfw.colToSave.append(f"{var}_bin")

        varToSave = Utilities.ListToVector(list(set(dfw.colToSave)))
        tmp_fileName = os.path.join(workingDir, f"{fullTreeName}.root")
        tmp_fileNames.append(tmp_fileName)
        print("Creating snapshot")
        snaps.append(
            dfw.df.Snapshot(fullTreeName, tmp_fileName, varToSave, snapshotOptions)
        )

    # Variations taken from the file: one dataframe per tree, as without kinematic variations.
    centralTree = None
    centralCaches = None
    allRootFiles = {}
    if computed and stored and stored[0][0] != central:
        # The shifted trees read their deltas against the central tree of the file.
        _, _, centralTree, centralCaches = Utilities.CreateDataFrame(
            treeName=treeName,
            fileName=inFileName,
            caches=cacheFileNames,
            files=allRootFiles,
            central=central,
            filter_valid=False,
        )
    for unc_source, unc_scale in stored:
        print(f"Processing events for {unc_source} {unc_scale}")
        isCentral = unc_source == central
        fullTreeName = tree_name(unc_source, unc_scale)
        if variations.compute and not Utilities.HasTree(inFileName, fullTreeName):
            raise RuntimeError(
                f"Source {unc_source} is neither stored in {inFileName} nor listed in "
                "kinematic_variations.compute."
            )
        df_orig, df, tree, cacheTrees = Utilities.CreateDataFrame(
            treeName=fullTreeName,
            fileName=inFileName,
            caches=cacheFileNames,
            files=allRootFiles,
            centralTree=centralTree,
            centralCaches=centralCaches,
            central=central,
            filter_valid=True,
        )
        if isCentral:
            centralTree = tree
            centralCaches = cacheTrees
            foreign_count = Utilities.book_era_check(df, setup.global_params["era"])
        ROOT.RDF.Experimental.AddProgressBar(df_orig)
        df = apply_event_selection(df)
        if computed:
            df = interface.apply(
                df,
                unc_source,
                unc_scale,
                computed=False,
                corrections=corrections,
                setup=setup,
                isData=isData,
            )
        book(df, unc_source, unc_scale)

    # Variations computed here: one event loop, one branch per variation, from the central tree
    # with the caches of every variation attached.
    if computed:
        variation_files = {}
        df_orig, base, _, _ = Utilities.CreateDataFrame(
            treeName=treeName,
            fileName=inFileName,
            caches=cacheFileNames,
            files=variation_files,
            central=central,
            filter_valid=True,
            variationCaches={v: tree_name(*v) for v in computed},
        )
        if foreign_count is None:
            foreign_count = Utilities.book_era_check(base, setup.global_params["era"])
        ROOT.RDF.Experimental.AddProgressBar(df_orig)
        base = apply_event_selection(base)
        if hasattr(interface, "input_columns"):
            Variations.check_input_columns(
                base,
                interface.input_columns(
                    corrections=corrections, setup=setup, isData=isData
                ),
                inFileName,
            )
        if hasattr(interface, "prepare"):
            base = interface.prepare(
                base, corrections=corrections, setup=setup, isData=isData
            )
        for unc_source, unc_scale in computed:
            print(f"Computing events for {unc_source} {unc_scale}")
            df = Utilities.ExposeVariationCaches(
                base, list(cacheFileNames), unc_source, unc_scale
            )
            df = interface.apply(
                df,
                unc_source,
                unc_scale,
                computed=True,
                corrections=corrections,
                setup=setup,
                isData=isData,
            )
            badMET_flag_runs = setup.global_params.get("badMET_flag_runs", [])
            if isData and badMET_flag_runs and "MET_flags" in setup.global_params:
                # Waived at production for a Central computed here (anaTupleProducer).
                df = Baseline.applyBadMETfilter(df, badMET_flag_runs, isData)
                df = df.Filter("Flag_ecalBadCalibFilter", "bad-MET filter")
            book(df, unc_source, unc_scale, computed_here=True)

    if snapshotOptions.fLazy == True:
        ROOT.RDF.RunGraphs(snaps)
    unfilled = [(cache, n.GetValue()) for cache, n in unfilled_counts]
    unfilled = [f"{cache} ({n} events)" for cache, n in unfilled if n > 0]
    if unfilled:
        raise RuntimeError(
            f"Selected events have no computed cache row in {', '.join(unfilled)}: the cache was "
            "made for another selection. Produce the AnalysisCache again."
        )
    Utilities.check_era(foreign_count, setup.global_params["era"], inFileName)

    return tmp_fileNames


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--era", required=True, type=str)
    parser.add_argument("--inFile", required=True, type=str)
    parser.add_argument("--outFile", required=True, type=str)
    parser.add_argument("--cacheFiles", required=False, type=str, default=None)
    parser.add_argument(
        "--aggregatedCacheFiles", required=False, type=str, default=None
    )
    parser.add_argument("--dataset", required=True, type=str)
    parser.add_argument("--histTupleDef", required=True, type=str)
    parser.add_argument(
        "--compute_unc_variations", type=Utilities.str_to_bool, default=False
    )
    parser.add_argument(
        "--compute_rel_weights", type=Utilities.str_to_bool, default=False
    )
    parser.add_argument("--customisations", type=str, default=None)
    parser.add_argument("--compressionLevel", type=int, default=9)
    parser.add_argument("--compressionAlgo", type=str, default="LZMA")
    parser.add_argument("--channels", type=str, default=None)
    parser.add_argument("--nEvents", type=int, default=None)
    parser.add_argument("--evtIds", type=str, default=None)
    parser.add_argument("--LAWrunVersion", required=True, type=str)
    parser.add_argument("--user-custom", type=str, default=None)
    parser.add_argument("--nThreads", type=int, default=1)

    args = parser.parse_args()
    startTime = time.time()

    ROOT.gROOT.ProcessLine(".include " + os.environ["FLAF_PATH"])
    ROOT.gROOT.ProcessLine('#include "include/Utilities.h"')

    setup = Setup.getGlobal(
        os.environ["ANALYSIS_PATH"],
        args.era,
        args.LAWrunVersion,
        user_custom_file=args.user_custom,
    )

    setup.global_params["channels_to_consider"] = (
        args.channels.split(",")
        if args.channels
        else setup.global_params["channelSelection"]
    )
    process_name = (
        setup.datasets[args.dataset]["process_name"]
        if args.dataset != "data"
        else "data"
    )
    setup.global_params["process_name"] = process_name
    process_group = (
        setup.datasets[args.dataset]["process_group"]
        if args.dataset != "data"
        else "data"
    )
    setup.global_params["process_group"] = process_group

    isData = process_group == "data"

    setup.global_params["compute_rel_weights"] = (
        args.compute_rel_weights and process_group != "data"
    )
    setup.global_params["compute_unc_variations"] = (
        args.compute_unc_variations and process_group != "data"
    )
    cacheFileNames = {}
    if args.cacheFiles:
        for entry in args.cacheFiles.split(","):
            name, file = entry.split(":")
            if name in cacheFileNames:
                raise RuntimeError(f"Cache file for {name} already specified.")
            cacheFileNames[name] = file

    aggregatedCacheNames = {}
    if args.aggregatedCacheFiles:
        for entry in args.aggregatedCacheFiles.split(","):
            name, file = entry.split(":", 1)
            if name in aggregatedCacheNames:
                raise RuntimeError(f"Aggregated cache for {name} already specified.")
            aggregatedCacheNames[name] = file

    histTupleDef = Utilities.load_module(args.histTupleDef)

    snapshotOptions = ROOT.RDF.RSnapshotOptions()
    snapshotOptions.fOverwriteIfExists = False
    snapshotOptions.fLazy = False
    snapshotOptions.fMode = "RECREATE"
    snapshotOptions.fCompressionAlgorithm = getattr(
        ROOT.ROOT.RCompressionSetting.EAlgorithm, "k" + args.compressionAlgo
    )
    snapshotOptions.fCompressionLevel = args.compressionLevel

    tmp_fileNames = createHistTuple(
        setup=setup,
        dataset_name=args.dataset,
        inFileName=args.inFile,
        cacheFileNames=cacheFileNames,
        aggregatedCacheNames=aggregatedCacheNames,
        snapshotOptions=snapshotOptions,
        range=args.nEvents,
        evtIds=args.evtIds,
        histTupleDef=histTupleDef,
        isData=isData,
        workingDir=os.path.dirname(args.outFile),
        nThreads=args.nThreads,
    )
    hadd_parallel(args.outFile, tmp_fileNames)
    if os.path.exists(args.outFile) and len(tmp_fileNames) != 0:
        for file_syst in tmp_fileNames:
            if file_syst != args.outFile:
                os.remove(file_syst)

    executionTime = time.time() - startTime
    print("Execution time in seconds: " + str(executionTime))
