"""Kinematic variations (energy scales and resolutions of the reconstructed objects, MET): which
ones the anaTuple stores, and which ones the analysis stages compute on top of it.

Configured by the optional `kinematic_variations` block of the analysis's global.yaml:

    kinematic_variations:
      compute: [Central, JES_Total]   # computed at AnalysisCache and HistTuple
      store: consumed                 # all (default) | consumed
      interface: Analysis/variations.py

Without the block nothing is computed and every variation the producer makes is stored.
"""

import json

CENTRAL = "Central"
# The record an anaTuple keeps of its kinematic corrections (a TNamed with a JSON title).
RECORD_NAME = "variation_config"
STORE_MODES = ("all", "consumed")
KEYS = ("compute", "store", "interface")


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
