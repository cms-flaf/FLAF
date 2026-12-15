"""Kinematic variations (energy scales and resolutions of the reconstructed objects, MET): which
ones the anaTuple stores, and which ones the analysis stages compute on top of it.

Configured by the optional `kinematic_variations` block of the analysis's global.yaml:

    kinematic_variations:
      compute: [Central, JES_Total]   # computed at AnalysisCache and HistTuple
      store: consumed                 # all (default) | consumed
      interface: Analysis/variations.py

Without the block nothing is computed and every variation the producer makes is stored.

The variation interface is a module with
    prepare(df, *, corrections, setup, isData) -> df     once, on the dataframe all computed
                                                       variations branch from (optional);
    apply(df, source, scale, *, computed, corrections, setup, isData) -> df
                                                       per variation, Central included;
    input_columns(*, corrections, setup, isData) -> [columns that prepare/apply read] (optional).
Without `interface`, the standard one of this module is used: the kinematic corrections of
Corrections on the NanoAOD branches, as at AnaTuple production.
"""

import json
import os

CENTRAL = "Central"
# The record an anaTuple keeps of its kinematic corrections (a TNamed with a JSON title).
RECORD_NAME = "variation_config"
STORE_MODES = ("all", "consumed")
KEYS = ("compute", "store", "interface")
# The stages that compute the listed sources.
DOWNSTREAM_STAGES = ("AnalysisCache", "HistTuple")


class KinematicVariations:
    def __init__(self, global_params, weights_config):
        cfg = global_params.get("kinematic_variations")
        if cfg is None:
            cfg = {}
        if not isinstance(cfg, dict):
            raise RuntimeError(
                f"kinematic_variations must be a mapping, got {type(cfg).__name__}."
            )
        unknown = sorted(set(cfg) - set(KEYS))
        if unknown:
            raise RuntimeError(
                f"Unknown kinematic_variations keys {unknown}; known: {list(KEYS)}."
            )

        # The shape sources the analysis histograms (weights.yaml `shape`), in their order.
        self.consumed = list(weights_config.get("shape", {}) or {})

        self.compute = list(cfg.get("compute", []) or [])
        unknown_sources = [
            s for s in self.compute if s != CENTRAL and s not in self.consumed
        ]
        if unknown_sources:
            raise RuntimeError(
                f"kinematic_variations.compute lists {unknown_sources}, which are not shape "
                f"sources of weights.yaml ({self.consumed})."
            )
        if len(set(self.compute)) != len(self.compute):
            raise RuntimeError(
                f"kinematic_variations.compute lists a source twice: {self.compute}."
            )

        self.store = cfg.get("store", "all")
        if self.store not in STORE_MODES:
            raise RuntimeError(
                f"kinematic_variations.store must be one of {STORE_MODES}, got {self.store!r}."
            )
        self.interface = cfg.get("interface")

    def is_computed(self, source):
        return source in self.compute

    def interface_module(self):
        """The analysis's variation interface, or the standard one."""
        import sys

        if self.interface is None:
            return sys.modules[__name__]
        from FLAF.Common.Utilities import load_module

        module = load_module(os.path.join(os.environ["ANALYSIS_PATH"], self.interface))
        if not hasattr(module, "apply"):
            raise RuntimeError(
                f"The variation interface {self.interface} has no apply()."
            )
        return module

    def stored_sources(self):
        """The sources whose variation trees the producer writes, Central first; None for all of
        them (today's behaviour)."""
        if self.store == "all":
            return None
        return [CENTRAL] + [s for s in self.consumed if not self.is_computed(s)]


def record_json(record):
    return json.dumps(record, sort_keys=True, indent=1)


def read_record(file_name):
    """The variation_config record of an anaTuple file, or None for a file without it."""
    import ROOT

    root_file = ROOT.TFile.Open(file_name, "READ")
    if not root_file or root_file.IsZombie():
        raise RuntimeError(f"Cannot open {file_name}")
    try:
        obj = root_file.Get(RECORD_NAME)
        return None if not obj else json.loads(str(obj.GetTitle()))
    finally:
        root_file.Close()


def check_production_corrections(variations, to_apply_names):
    """Raise if Central is computed downstream and a correction that reads reconstructed objects is
    applied at production: the analysis selects its objects on the computed Central, downstream.
    """
    from Corrections.Corrections import Corrections

    if not variations.is_computed(CENTRAL):
        return
    at_production = sorted(
        name
        for name in to_apply_names
        if name in Corrections.object_dependent_corrections
    )
    if at_production:
        raise RuntimeError(
            "Central is computed downstream (kinematic_variations.compute), but the corrections "
            f"{at_production} read reconstructed objects and are applied at AnaTuple: apply "
            "them at AnalysisCache and HistTuple instead."
        )


def correction_stages(params):
    """The stages of a correction entry of the configuration."""
    stages = list(params.get("stages", []))
    if "stage" in params:
        stages.append(params["stage"])
    return stages


def check_kinematic_corrections(variations, global_params, stage):
    """Raise if the analysis computes kinematic variations downstream and a kinematic correction
    is not applied at `stage`: the variations computed there would miss it."""
    if not variations.compute:
        return
    from Corrections.Corrections import Corrections

    missing = sorted(
        name
        for name, params in (global_params.get("corrections") or {}).items()
        if name in Corrections.kinematic_corrections
        and stage not in correction_stages(params)
    )
    if missing:
        raise RuntimeError(
            f"Kinematic variations are computed at {stage} (kinematic_variations.compute), but "
            f"the kinematic corrections {missing} are not applied there: add {stage} to their "
            "stages."
        )


def check_object_dependent_corrections(global_params, stage):
    """Raise unless every correction that reads reconstructed objects (weights, the bosonic
    recoil) is applied at `stage`: on a variation computed downstream, nothing computed it at
    production."""
    from Corrections.Corrections import Corrections

    missing = [
        name
        for name, params in (global_params.get("corrections") or {}).items()
        if name in Corrections.object_dependent_corrections
        and stage not in correction_stages(params)
    ]
    if missing:
        raise RuntimeError(
            f"Kinematic variations are computed at {stage}, but the corrections {missing} read "
            f"reconstructed objects and are not applied at {stage}: add {stage} to their stages."
        )


def check_record(file_record, own_record, file_name):
    """Raise unless the kinematic corrections an anaTuple was produced with (its record) are the
    ones this job applies. own_record is Corrections.kinematicRecord() of this job."""
    from Corrections.Corrections import Corrections

    if file_record is None:
        raise RuntimeError(
            f"{file_name} has no {RECORD_NAME} record (produced before it existed), so the "
            "variations computed here cannot be checked against the ones taken from the file. "
            "Compute every consumed source and Central downstream, or produce new anaTuples."
        )
    produced = file_record["kinematic_corrections"]
    # MET is recorded with any kinematic correction: checked last, a missing correction is
    # reported by its own name.
    names = sorted(set(produced) | set(own_record), key=lambda n: (n == "MET", n))
    for name in names:
        if name == "MET" and name in produced and name in own_record:
            produced_met = produced["MET"]["options"]["met_type"]
            own_met = own_record["MET"]["options"]["met_type"]
            if produced_met != own_met:
                raise RuntimeError(
                    f"{file_name} was produced with met_type {produced_met}, the configuration "
                    f"here gives {own_met}: produce new anaTuples."
                )
            continue
        if name not in own_record or name not in produced:
            where = "at production only" if name in produced else "here only"
            raise RuntimeError(
                f"{file_name}: the kinematic correction {name} is applied {where}. Compute "
                "every variation that uses it downstream (kinematic_variations.compute), or "
                "produce new anaTuples."
            )
        if Corrections.kinematicRecordKey(
            produced[name]
        ) != Corrections.kinematicRecordKey(own_record[name]):
            raise RuntimeError(
                f"{file_name} was produced with another {name} than the configuration here "
                f"gives:\nproduction: {record_json(produced[name])}\n"
                f"here: {record_json(own_record[name])}\nCompute {name} downstream "
                "(kinematic_variations.compute), or produce new anaTuples."
            )


# The standard variation interface: the kinematic corrections of Corrections applied to the
# NanoAOD branches the anaTuple keeps, as anaTupleProducer applies them.


def prepare(df, *, corrections, setup, isData):
    import FLAF.Common.BaselineSelection as Baseline

    nano_version = setup.global_params["nano_version"]
    df = Baseline.CreateRecoP4(df, nano_version=nano_version)
    df, _ = corrections.applyScaleUncertainties(
        df, Baseline.ana_reco_object_collections[nano_version]
    )
    return df


def apply(df, source, scale, *, computed, corrections, setup, isData):
    if not computed:
        return df
    import FLAF.Common.BaselineSelection as Baseline
    from Corrections.CorrectionsCore import getSystName

    return Baseline.SelectRecoP4(
        df,
        getSystName(source, scale),
        setup.global_params["nano_version"],
        setup.global_params["met_type"],
    )


def input_columns(*, corrections, setup, isData):
    return standard_input_columns(corrections, setup.global_params, isData)


def standard_input_columns(corrections, global_params, isData):
    """The columns the standard interface reads: the inputs of the kinematic corrections of
    `corrections`, the four-momenta of FLAF's object collections, and the inputs of the data
    bad-MET filter. "a|b" is satisfied by either."""
    import FLAF.Common.BaselineSelection as Baseline

    columns = set(corrections.kinematicInputBranches())
    for obj in Baseline.ana_reco_object_collections[global_params["nano_version"]]:
        if "MET" in obj:
            columns.update([f"{obj}_pt", f"{obj}_phi"])
        else:
            columns.update(f"{obj}_{v}" for v in ["pt", "eta", "phi", "mass"])
    # CreateRecoP4 also reads these beyond the four-momenta.
    columns.update(["Muon_bsConstrainedPt", "FatJet_msoftdrop"])
    if isData and global_params.get("badMET_flag_runs"):
        # Baseline.applyBadMETfilter, run downstream on a computed Central.
        columns.update(["run", "Jet_neEmEF", "Jet_chEmEF", "Flag_ecalBadCalibFilter"])
    # CreateRecoP4 derives Electron_superclusterEta from Electron_deltaEtaSC where it is missing.
    if "Electron_superclusterEta" in columns:
        columns.discard("Electron_superclusterEta")
        columns.add("Electron_superclusterEta|Electron_deltaEtaSC")
    return sorted(columns)


def check_input_columns(df, columns, file_name):
    """Raise with every missing column; "a|b" is satisfied by either."""
    missing = [c for c in columns if not any(df.HasColumn(alt) for alt in c.split("|"))]
    if missing:
        raise RuntimeError(
            f"{file_name} lacks the columns {missing}, which the kinematic variations computed "
            "here read. Store them in the anaTuple, or store the variations at production."
        )
