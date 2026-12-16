import os
import sys
import re
import yaml
import json
import copy
import law

from FLAF.RunKit.envToJson import get_cmsenv
from FLAF.RunKit.law_wlcg import WLCGFileSystem
from FLAF.RunKit.pathCacheClient import ServerUnavailable, checked_server_address
from FLAF.RunKit.run_tools import on_batch_node
from FLAF.Common.Utilities import create_processor_instances
from FLAF.Common import HistBooking
from FLAF.Common.DataDriven import validate_data_driven


def resolve_user_custom_path(user_custom):
    """Resolve --user-custom on the submit host or a remote worker.

    Absolute submit-host paths are missing on CRAB/HTCondor bundle workers.
    Jobs stage the file as a job input; law renames it with a source-path hash
    suffix (``name_<hash>.yaml``). Search common job dirs for the basename or
    a hashed variant. Returns an absolute path when a file is found.
    """

    def _abs_if_file(p):
        if p and os.path.isfile(p):
            return os.path.abspath(p)
        return None

    if not user_custom:
        return user_custom
    path = user_custom
    if not os.path.isabs(path):
        ana = os.getenv("ANALYSIS_PATH") or ""
        path = os.path.join(ana, path) if ana else path
    found = _abs_if_file(path)
    if found:
        return found
    base = os.path.basename(user_custom)
    stem, ext = os.path.splitext(base)
    search_dirs = [
        os.environ.get("LAW_JOB_INIT_DIR", ""),
        os.environ.get("LAW_JOB_HOME", ""),
        "/srv",
        os.getcwd(),
        os.getenv("ANALYSIS_PATH") or "",
    ]
    for d in search_dirs:
        if not d:
            continue
        found = _abs_if_file(os.path.join(d, base))
        if found:
            return found
        if not os.path.isdir(d):
            continue
        try:
            for name in os.listdir(d):
                if name.startswith(stem + "_") and name.endswith(ext):
                    found = _abs_if_file(os.path.join(d, name))
                    if found:
                        return found
        except OSError:
            pass
    return path


_local_path_cache_server = []


def local_path_cache_server():
    """The socket of this user's path-cache server on this machine, or None when its
    directory is not private to this user: anyone could then put a socket there, so the
    process works from its own cache. Checked once per process; the process's cache starts
    the server when it does not answer, and works alone while it cannot."""
    if not _local_path_cache_server:
        try:
            _local_path_cache_server.append(checked_server_address())
        except ServerUnavailable as e:
            print(
                f"Setup: the path-cache server is not used ({e}); this process lists every "
                "directory it looks at itself and shares nothing it learns",
                file=sys.stderr,
            )
            _local_path_cache_server.append(None)
    return _local_path_cache_server[0]


def select_items(all_items, filters):
    def name_match(name, pattern):
        if pattern[0] == "^":
            return re.match(pattern, name) is not None
        return name == pattern

    selected_items = {c for c in all_items}
    excluded_items = set()
    keep_prefix = "keep "
    drop_prefix = "drop "
    used_filters = set()
    for item_filter in filters:
        if item_filter.startswith(keep_prefix):
            keep = True
            items_from = excluded_items
            items_to = selected_items
            prefix = keep_prefix
        elif item_filter.startswith(drop_prefix):
            keep = False
            items_from = selected_items
            items_to = excluded_items
            prefix = drop_prefix
        else:
            raise RuntimeError(f'Unsupported filter = "{item_filter}".')
        pattern = item_filter[len(prefix) :]
        if len(pattern) == 0:
            raise RuntimeError(f"Filter with an empty pattern expression.")

        to_move = [item for item in items_from if name_match(item, pattern)]
        if len(to_move) > 0:
            used_filters.add(item_filter)
            for column in to_move:
                items_from.remove(column)
                items_to.add(column)

    unused_filters = set(filters) - used_filters
    if len(unused_filters) > 0:
        print("Unused filters: " + " ".join(unused_filters))

    return list(sorted(selected_items))


class Config:
    def __init__(
        self, name, paths, file_names, special_items_prefix=".", extra_file=None
    ):
        self.name = name
        yaml_str = ""
        self.considered_paths = []
        for path in paths:
            for file_name in file_names:
                full_path = os.path.join(path, file_name)
                self.considered_paths.append(full_path)
                if os.path.exists(full_path):
                    with open(full_path, "r") as f:
                        yaml_str += f.read() + "\n"
        if extra_file is not None:
            if not os.path.exists(extra_file):
                raise RuntimeError(f"extra_file not found: {extra_file}")
            self.considered_paths.append(extra_file)
            with open(extra_file, "r") as f:
                yaml_str += f.read() + "\n"
        if len(yaml_str) == 0:
            raise RuntimeError(
                f"No configuration files {file_names} found in paths {paths}."
            )
        config_dict = yaml.safe_load(yaml_str)
        if config_dict is None:
            config_dict = {}
        if special_items_prefix is not None:
            config_dict = {
                k: v
                for k, v in config_dict.items()
                if not k.startswith(special_items_prefix)
            }
        self.config_dict = config_dict

    def __getitem__(self, key):
        value = self.config_dict.get(key, None)
        if value is None:
            raise KeyError(f'Key "{key}" not found in {self.name} configuration.')
        return value

    def __setitem__(self, key, value):
        self.config_dict[key] = value

    def __contains__(self, key):
        return key in self.config_dict

    def get(self, key, default=None):
        return self.config_dict.get(key, default)

    def keys(self):
        return self.config_dict.keys()

    def items(self):
        return self.config_dict.items()

    def values(self):
        return self.config_dict.values()


class PhysicsModel:
    allowed_process_types = set(["backgrounds", "signals", "data"])
    other_attributes = set(["name", "apply_signal_params"])

    def __init__(self, name, model_dict):
        self.name = name
        extra_keys = (
            model_dict.keys()
            - PhysicsModel.allowed_process_types
            - PhysicsModel.other_attributes
        )
        if len(extra_keys) > 0:
            raise RuntimeError(
                f"Physics model '{name}' contains invalid process types: {extra_keys}"
            )
        # false: every variable is filled for every dataset, whatever its signal_params
        self.apply_signal_params = model_dict.get("apply_signal_params", True)
        if not isinstance(self.apply_signal_params, bool):
            raise RuntimeError(
                f"Physics model '{name}': apply_signal_params must be true or false, got "
                f"{self.apply_signal_params!r}"
            )
        self._processes = {}
        for key in PhysicsModel.allowed_process_types:
            items = model_dict.get(key, [])
            for item in items:
                if item in self._processes:
                    raise RuntimeError(
                        f"Process '{item}' is defined multiple times in physics model '{name}'."
                    )
                self._processes[item] = key
        # The listing as written in phys_models.yaml; a meta-process is replaced in
        # _processes by its expanded members but stays here.
        self._listed_processes = dict(self._processes)
        self._base_processes = {}
        self.meta_processes = {}

    def processes(self, process_type=None):
        if process_type is None:
            return list(self._processes.keys())
        return [
            proc for proc, p_type in self._processes.items() if p_type == process_type
        ]

    def process_type(self, process_name):
        if process_name not in self._processes:
            raise RuntimeError(
                f"Process '{process_name}' not found in physics model '{self.name}'."
            )
        return self._processes[process_name]

    def is_listed(self, process_name):
        """Whether phys_models.yaml lists the process, meta-processes included."""
        return process_name in self._listed_processes

    def listed_process_type(self, process_name):
        """Role of a process as phys_models.yaml lists it, meta-processes included."""
        if process_name not in self._listed_processes:
            raise RuntimeError(
                f"Process '{process_name}' is not listed in physics model '{self.name}'."
            )
        return self._listed_processes[process_name]

    def replace_process(
        self, old_process_name, new_process_names, ignore_missing=False
    ):
        if old_process_name not in self._processes:
            if ignore_missing:
                return
            raise RuntimeError(
                f"Process '{old_process_name}' not found in physics model '{self.name}'."
            )
        process_type = self._processes[old_process_name]
        del self._processes[old_process_name]
        for new_process_name in new_process_names:
            if new_process_name in self._processes:
                raise RuntimeError(
                    f"Process '{new_process_name}' already exists in physics model '{self.name}'."
                )
            self._processes[new_process_name] = process_type

    def select_processes(self, filters):
        orig = set(self._processes.keys())
        selected = set(select_items(orig, filters))
        if len(selected) == 0:
            orig_base = []
            for bases in self._base_processes.values():
                orig_base.extend(bases)
            selected_base = set(select_items(set(orig_base), filters))
            if len(selected_base) == 0:
                raise RuntimeError(
                    f"No processes selected in physics model '{self.name}' with filters: {filters}"
                )
            selected = set()
            for process_name, base_process_names in self._base_processes.items():
                if any(base in selected_base for base in base_process_names):
                    selected.add(process_name)
            if len(selected) != 1:
                raise RuntimeError(
                    f"Multiple processes selected via base processes in physics model '{self.name}' with filters: {filters}"
                )
        else:
            selected_base = None
        to_remove = set(self._processes.keys()) - selected
        for process_name in to_remove:
            del self._processes[process_name]
            if process_name in self._base_processes:
                del self._base_processes[process_name]
        if selected_base is not None:
            for process_name, base_process_names in self._base_processes.items():
                new_bases = [
                    base for base in base_process_names if base in selected_base
                ]
                self._base_processes[process_name] = new_bases

    def set_base_processes(self, process_name, base_process_names):
        if process_name not in self._processes:
            raise RuntimeError(
                f"Process '{process_name}' not found in physics model '{self.name}'."
            )
        self._base_processes[process_name] = base_process_names

    def base_processes(self, process_name):
        if process_name not in self._processes:
            raise RuntimeError(
                f"Process '{process_name}' not found in physics model '{self.name}'."
            )
        if process_name not in self._base_processes:
            raise RuntimeError(f"Base processes for '{process_name}' are not set.")
        return self._base_processes[process_name]


def apply_customisations(config_dict, customisations):
    if customisations is None or len(customisations) == 0:
        return
    if type(customisations) == str:
        customisations = customisations.split(";")
    if type(customisations) != list:
        raise RuntimeError(f"Invalid type of customisations: {type(customisations)}")
    for customisation in customisations:
        substrings = customisation.split("=")
        if len(substrings) != 2:
            raise RuntimeError("len of substring is not 2!")
        value = substrings[-1]
        key_entries = substrings[0].split(".")
        cfg_entry = config_dict
        for key in key_entries[:-1]:
            cfg_entry = cfg_entry[key]
        entry_type = type(cfg_entry[key_entries[-1]])
        cfg_entry[key_entries[-1]] = entry_type(value)
        #     if key in config_dict.keys():
        #         cfg_entry = cfg_entry[key]
        # if key_entries[-1] in config_dict.keys():
        #     entry_type = type(cfg_entry[key_entries[-1]])
        #     cfg_entry[key_entries[-1]] = entry_type(value)


#: Every era of the C++ `Period` enum (include/AnalysisTools.h) and its value, which is also
#: the per-event `period` column of every AnaTuple.
ERA_IDS = {
    "Run2_2016_HIPM": 1,
    "Run2_2016": 2,
    "Run2_2017": 3,
    "Run2_2018": 4,
    "Run3_2022": 5,
    "Run3_2022EE": 6,
    "Run3_2023": 7,
    "Run3_2023BPix": 8,
    "Run3_2024": 9,
    "Run3_2025": 10,
    "Run3_2026": 11,
}


class UnknownEraError(ValueError):
    pass


#: A branch of a workflow over several eras is numbered `era id * ERA_BRANCH_STRIDE + its number
#: in the era's own branch map`, so an era's branches have the same numbers in every era set.
#: The largest single-era map is far below the stride (~37k branches, Run3_2022EE AnaTuples).
ERA_BRANCH_STRIDE = 1_000_000
ERA_BY_ID = {era_id: era for era, era_id in ERA_IDS.items()}


def era_branch(era, local):
    """The number of branch `local` of `era`'s own map in a workflow over several eras."""
    if era not in ERA_IDS:
        raise UnknownEraError(f"unknown era {era}")
    if not 0 <= local < ERA_BRANCH_STRIDE:
        raise ValueError(
            f"branch {local} of {era} is outside 0..{ERA_BRANCH_STRIDE - 1}, the numbers "
            "one era can take in a workflow over several eras"
        )
    return ERA_IDS[era] * ERA_BRANCH_STRIDE + local


def split_era_branch(branch):
    """(era, local branch) of a branch number of a workflow over several eras; the era is None
    when the number belongs to no era."""
    if branch < 0:
        return None, branch
    return ERA_BY_ID.get(branch // ERA_BRANCH_STRIDE), branch % ERA_BRANCH_STRIDE


_ERA_LINE = re.compile(r"^era:\s*(\S+)\s*$", re.MULTILINE)


def known_eras(ana_path):
    """The eras FLAF configures: the directories `<ana_path>/FLAF/config/<era>` whose
    global.yaml says `era: <era>`."""
    config_dir = os.path.join(ana_path, "FLAF", "config")
    eras = []
    for name in sorted(os.listdir(config_dir)):
        path = os.path.join(config_dir, name, "global.yaml")
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            match = _ERA_LINE.search(f.read())
        if match and match.group(1) == name:
            eras.append(name)
    return eras


def era_groups(ana_path):
    """{meta-era: its eras, sorted} as the `era_groups:` of FLAF's and the analysis's
    global.yaml list them. A meta-era is the sum of its eras: it has no configuration of its
    own, and only the stages that sum (HistMergerTask) and those reading the sum take it.
    Without an analysis path there is no configuration, and so no meta-era.
    """
    groups = {}
    if not ana_path:
        return groups
    for path in (
        os.path.join(ana_path, "FLAF", "config", "global.yaml"),
        os.path.join(ana_path, "config", "global.yaml"),
    ):
        if os.path.isfile(path):
            with open(path) as f:
                groups.update((yaml.safe_load(f) or {}).get("era_groups") or {})
    return {name: tuple(sorted(set(members or ()))) for name, members in groups.items()}


def expand_meta_era(eras, groups):
    """The eras `eras` stand for: a meta-era of `groups` given alone stands for its eras,
    anything else for itself."""
    eras = tuple(eras)
    if len(eras) == 1 and eras[0] in groups:
        return groups[eras[0]]
    return eras


def check_meta_era(name, members, eras):
    """Raise unless meta-era `name` is the sum of known `eras` and not itself an era."""
    if name in eras:
        raise ValueError(f"era_groups: {name} is an era, not a group of eras")
    unknown = [era for era in members if era not in eras]
    if unknown or not members:
        raise UnknownEraError(
            f"era_groups: {name} lists unknown eras {unknown or list(members)}; known "
            f"eras: {', '.join(eras)}"
        )


def meta_eras(ana_path):
    """era_groups(), each group checked against the known eras."""
    groups = era_groups(ana_path)
    if groups:
        eras = known_eras(ana_path)
        for name, members in groups.items():
            check_meta_era(name, members, eras)
    return groups


# Parameters of the anaTuple production. An analysis that has an `anaTuple` section in its
# global.yaml keeps them there, under the first name; one without the section keeps them at top
# level, under the second name (None: section only).
ANATUPLE_PARAMS = {
    "definition": "anaTupleDef",
    "merge_drop_columns": "anaTupleMerge_drop_columns",
    "shift_invariant_columns": "anaTuple_shift_invariant_columns",
    "scheduling": "anaTuple_scheduling",
    "use_cmssw_env": "use_cmssw_env_AnaTupleProduction",
    "events_per_file": "nEventsPerFile",
    "trigger_objects": None,
    "selection": None,
    "gen_particles": None,
}


def check_anaTuple_section(global_params):
    section = global_params.get("anaTuple")
    if section is None:
        return
    if not isinstance(section, dict):
        raise RuntimeError(
            f"'anaTuple' must be a mapping of production parameters, got {type(section).__name__}."
        )
    unknown = sorted(set(section) - set(ANATUPLE_PARAMS))
    if unknown:
        raise RuntimeError(
            f"Unknown anaTuple parameters {unknown}; known: {sorted(ANATUPLE_PARAMS)}."
        )
    at_top = {
        old: new
        for new, old in ANATUPLE_PARAMS.items()
        if old is not None and old in global_params
    }
    if at_top:
        moves = ", ".join(f"{old} -> anaTuple.{new}" for old, new in at_top.items())
        raise RuntimeError(
            f"Production parameters at top level next to the 'anaTuple' section: move them into it ({moves})."
        )


def anaTupleParam(global_params, name, default=None):
    """A parameter of the anaTuple production, from the `anaTuple` section if the analysis has
    one, otherwise from its top-level name."""
    if name not in ANATUPLE_PARAMS:
        raise KeyError(f"Unknown anaTuple parameter '{name}'.")
    section = global_params.get("anaTuple")
    if section is not None:
        return section.get(name, default)
    old_name = ANATUPLE_PARAMS[name]
    if old_name is None:
        return default
    return global_params.get(old_name, default)


class Setup:
    _global_instances = {}

    def __init__(
        self,
        ana_path,
        era,
        law_run_version,
        custom_process_selection=None,
        custom_dataset_selection=None,
        custom_model_selection=None,
        customisations=None,
        user_custom_file=None,
    ):
        eras = known_eras(ana_path)
        if era not in eras:
            raise UnknownEraError(f"unknown era '{era}'; known eras: {', '.join(eras)}")
        self.ana_path = ana_path
        self.era = era
        self.law_run_version = law_run_version

        # Resolve user_custom for every caller (Task and standalone scripts). Relative
        # paths are rooted under ANALYSIS_PATH; absolute submit-host paths that are
        # missing on remote workers are remapped to staged job inputs (see
        # resolve_user_custom_path).
        if user_custom_file:
            user_custom_file = resolve_user_custom_path(user_custom_file)

        self.config_path_order = [
            os.path.join(ana_path, "FLAF", "config"),
            os.path.join(ana_path, "FLAF", "config", era),
            os.path.join(ana_path, "config"),
            os.path.join(ana_path, "config", era),
        ]

        self.global_params = Config(
            "global",
            self.config_path_order,
            ["global.yaml", "user_custom.yaml"],
            extra_file=user_custom_file,
        )

        reuse_mc_era = self.global_params.get("reuse_mc_from_era")
        if reuse_mc_era and "shared_mc" not in self.global_params:
            # All four layers, as for the era itself: an era's global.yaml may refer to
            # anchors defined in the top-level one (e.g. `<<: *corrections_default`).
            reuse_global = Config(
                f"global_{reuse_mc_era}",
                [
                    os.path.join(self.ana_path, "FLAF", "config"),
                    os.path.join(self.ana_path, "FLAF", "config", reuse_mc_era),
                    os.path.join(self.ana_path, "config"),
                    os.path.join(self.ana_path, "config", reuse_mc_era),
                ],
                ["global.yaml"],
            )
            if "shared_mc" in reuse_global:
                self.global_params["shared_mc"] = reuse_global["shared_mc"]

        apply_customisations(self.global_params, customisations)
        check_anaTuple_section(self.global_params)
        if self.global_params.get("era") != era:
            raise RuntimeError(
                f"era '{era}': the configuration says era: "
                f"{self.global_params.get('era')!r}. The key is set by "
                f"FLAF/config/{era}/global.yaml, and no other layer, user_custom file "
                "or customisation may change it."
            )

        phys_models = Config(
            "phys_models", self.config_path_order, ["phys_models.yaml"]
        )
        phys_model_name = self.global_params["phys_model"]
        if custom_model_selection is not None:
            phys_model_name = custom_model_selection
        print(f"Using physics model: {phys_model_name}")
        self.phys_model = PhysicsModel(phys_model_name, phys_models[phys_model_name])

        processes_config = Config(
            "processes", self.config_path_order, ["processes.yaml"]
        )
        processes = {}
        # process -> the process it belongs to in the hierarchy the physics model reaches:
        # the listed meta-process it was expanded from, or the group listing it in
        # sub_processes. Processes without a parent are absent.
        self._process_parents = {}
        for key, item in processes_config.items():
            if item.get("is_meta_process", False):
                # Two meta-processes can expand to the same member name; only a listed one
                # is the member's parent.
                meta_is_listed = self.phys_model.is_listed(key)
                new_process_names_for_model = []
                meta_setup = item["meta_setup"]
                dataset_name_pattern = meta_setup["dataset_name_pattern"]
                candidates = {}
                plot_color_idx = 0  # Used for indexing signal 'to_plot' colors
                for dataset in item["datasets"]:
                    cand_key = tuple(
                        str(tmp_key)
                        for tmp_key in re.match(dataset_name_pattern, dataset).groups()
                    )
                    if len(cand_key) != len(meta_setup["parameters"]):
                        raise RuntimeError(
                            f"Dataset '{dataset}' does not match pattern '{dataset_name_pattern}'."
                        )
                    if not cand_key in candidates:
                        candidates[cand_key] = []
                    candidates[cand_key].append(dataset)

                tmp_to_plot = []
                for local_to_plot in item["meta_setup"]["to_plot"]:
                    x = tuple(str(local_item) for local_item in local_to_plot)
                    tmp_to_plot.append(x)

                for cand_key, datasets in candidates.items():
                    new_process = copy.deepcopy(item)
                    proc_name = meta_setup["process_name"]
                    plot_name = meta_setup["name_pattern"]
                    for i, param in enumerate(meta_setup["parameters"]):
                        proc_name = proc_name.replace(f"${{{param}}}", str(cand_key[i]))
                        plot_name = plot_name.replace(f"${{{param}}}", str(cand_key[i]))
                    new_process["process_name"] = proc_name
                    new_process["datasets"] = datasets
                    new_process["name"] = plot_name
                    new_process["to_plot"] = cand_key in tmp_to_plot
                    new_process["color"] = "kBlack"
                    if new_process["to_plot"]:
                        new_process["color"] = new_process["meta_setup"]["plot_color"][
                            plot_color_idx
                        ]
                        plot_color_idx += 1
                    new_process["channels"] = (
                        self.global_params["channelSelection"]
                        if "channels" not in meta_setup.keys()
                        else meta_setup["channels"]
                    )
                    del new_process["meta_setup"]
                    del new_process["is_meta_process"]
                    processes[proc_name] = new_process
                    if meta_is_listed and proc_name != key:
                        self._process_parents[proc_name] = key
                    new_process_names_for_model.append(proc_name)

                self.phys_model.replace_process(
                    key, new_process_names_for_model, ignore_missing=True
                )
                self.phys_model.meta_processes[key] = new_process_names_for_model
            else:
                processes[key] = item

        self.histTuple_flavor = self.global_params["histTuple_flavor"]
        print(f"Using histTuple flavor {self.histTuple_flavor}")
        # The analysis' histogram booking plugin (hist_booking_module, Common/HistBooking.py), if any.
        self.hist_booking = HistBooking.load_plugin(self.global_params)
        self.histTuple_plot_vars = list(
            self.global_params["histTuple_flavors"][self.histTuple_flavor]["variables"]
        )
        self.histTuple_fullres_vars = list(
            self.global_params["histTuple_flavors"][self.histTuple_flavor][
                "fullResolution_variables"
            ]
        )

        # Optional top-level `variables:` from user_custom / global.yaml.
        # - When the active flavor already lists variables: treat as a restriction
        #   (keep only names in the list) — used by CI user_custom flavors.
        # - When the flavor list is empty (e.g. H_mumu default): use the list as the
        #   active plot/full-res set so user_custom alone can drive a short CI chain
        #   without requiring histTuple_flavor: CI.
        user_vars = self.global_params.get("variables")
        if user_vars:

            def _var_name(v):
                return v["name"] if isinstance(v, dict) else v

            selected = {_var_name(v) for v in user_vars}
            if self.histTuple_plot_vars:
                self.histTuple_plot_vars = [
                    v for v in self.histTuple_plot_vars if _var_name(v) in selected
                ]
                self.histTuple_fullres_vars = [
                    v for v in self.histTuple_fullres_vars if _var_name(v) in selected
                ]
            else:
                self.histTuple_plot_vars = list(user_vars)

        # Whether up/down-variation histograms are produced. The histTuple flavor usually
        # dictates this (uncertainties are only needed for the limit-setting shape variable),
        # so read it from the flavor config first, falling back to the global/user_custom
        # value for back-compatibility.
        self.compute_unc_histograms = self.global_params["histTuple_flavors"][
            self.histTuple_flavor
        ].get(
            "compute_unc_histograms",
            self.global_params.get("compute_unc_histograms", False),
        )

        # Safety check that the fullres or the plotvars do not have duplicates
        plotvar_dict = {}
        for var in self.histTuple_plot_vars:
            var_name = var["name"] if isinstance(var, dict) else var
            if var_name in plotvar_dict:
                raise RuntimeError(f"Duplicated plot variable name {var_name}")
            plotvar_dict[var_name] = var

        fullresvar_dict = {}
        for var in self.histTuple_fullres_vars:
            var_name = var["name"] if isinstance(var, dict) else var
            if var_name in fullresvar_dict:
                raise RuntimeError(
                    f"Duplicated full resolution variable name {var_name}"
                )
            fullresvar_dict[var_name] = var

        # Now a merged list removing the duplicates
        var_set = set()
        for var in list(plotvar_dict.values()) + list(fullresvar_dict.values()):
            var_name = var["name"] if isinstance(var, dict) else var
            var_set.add(var_name)
        self.histTuple_vars = list(var_set)

        def collect_base_processes(p_name, parent_name=None):
            if p_name not in processes:
                if parent_name is not None:
                    msg = f"Process '{p_name}' defined as sub_process of '{parent_name}' not found in processes configuration."
                else:
                    msg = f"Process '{p_name}' defined in physics model '{phys_model_name}' not found in processes configuration."
                raise RuntimeError(msg)
            process = processes[p_name]
            if parent_name is not None and "data_driven" in process:
                raise RuntimeError(
                    f"process '{p_name}': a data-driven process is listed in the physics "
                    f"model itself, not as a sub_process of '{parent_name}'"
                )
            if "sub_processes" in process:
                if "datasets" in process:
                    raise RuntimeError(
                        f"Process '{p_name}' cannot have both 'datasets' and 'sub_processes' defined."
                    )
                base_processes = []
                for sub_process in process["sub_processes"]:
                    known_parent = self._process_parents.setdefault(sub_process, p_name)
                    if known_parent != p_name:
                        raise RuntimeError(
                            f"Process '{sub_process}' belongs to both '{known_parent}' and '{p_name}'."
                        )
                    base_processes.extend(collect_base_processes(sub_process, p_name))
                return base_processes
            else:
                return [p_name]

        for process_name in self.phys_model.processes():
            base_processes = collect_base_processes(process_name)
            self.phys_model.set_base_processes(process_name, base_processes)
        if custom_process_selection is not None:
            if type(custom_process_selection) == str:
                custom_process_selection = custom_process_selection.split(",")
            expanded_selection = []
            for pattern in custom_process_selection:
                if (
                    hasattr(self.phys_model, "meta_processes")
                    and pattern in self.phys_model.meta_processes
                ):
                    expanded_selection.extend(self.phys_model.meta_processes[pattern])
                else:
                    expanded_selection.append(pattern)
            filters = ["drop ^.*"] + [
                f"keep {pattern}" for pattern in expanded_selection
            ]
            self.phys_model.select_processes(filters)
        # processes estimated from the merged histograms of the others (Common/DataDriven.py)
        self.data_driven_processes = {
            process_name: validate_data_driven(
                process_name,
                processes[process_name],
                self.phys_model.process_type(process_name),
            )
            for process_name in self.phys_model.processes()
            if "data_driven" in processes[process_name]
        }
        self.base_processes = {}
        self.parent_processes = {}
        for process_name in self.phys_model.processes():
            for b_process_name in self.phys_model.base_processes(process_name):
                b_process = processes[b_process_name]
                b_process["parent_process"] = process_name
                self.base_processes[b_process_name] = b_process
                self.parent_processes[process_name] = processes[process_name]

        all_datasets = Config("datasets", self.config_path_order, ["datasets.yaml"])
        # Copy MC/signal datasets from another era (2025 reuses 2024 Summer24 MC).
        reuse_mc_era = self.global_params.get("reuse_mc_from_era")
        if reuse_mc_era:
            reuse_paths = [
                os.path.join(self.ana_path, "FLAF", "config", reuse_mc_era),
                os.path.join(self.ana_path, "config", reuse_mc_era),
            ]
            reused = Config(f"datasets_{reuse_mc_era}", reuse_paths, ["datasets.yaml"])
            for name, desc in reused.items():
                if name in all_datasets.config_dict:
                    continue
                if isinstance(desc, dict) and "eraLetter" in desc:
                    continue
                all_datasets.config_dict[name] = desc
        active_datasets = {}
        for process_name, process in self.base_processes.items():
            for dataset_name in process.get("datasets", []):
                if dataset_name not in all_datasets.keys():
                    raise RuntimeError(
                        f"Dataset '{dataset_name}' for process '{process_name}' not found in datasets configuration."
                    )
                active_datasets[dataset_name] = all_datasets[dataset_name]
                active_datasets[dataset_name]["process_name"] = process_name
                active_datasets[dataset_name]["process_group"] = (
                    self.phys_model.process_type(process["parent_process"])
                )
                # The analysis-level anaTuple definition only receives the dataset entry,
                # so give it access to the settings declared for the dataset's process.
                active_datasets[dataset_name]["process_cfg"] = process
        if custom_dataset_selection is not None:
            if type(custom_dataset_selection) == str:
                custom_dataset_selection = custom_dataset_selection.split(",")
            filters = ["drop ^.*"] + [
                f"keep {pattern}" for pattern in custom_dataset_selection
            ]
            selected_datasets = select_items(set(active_datasets.keys()), filters)
            if len(selected_datasets) == 0:
                raise RuntimeError(
                    f"No datasets selected with a custom selection: {custom_dataset_selection}"
                )
            active_datasets = {key: active_datasets[key] for key in selected_datasets}
        self.datasets = active_datasets

        for process_name, process in (
            self.base_processes | self.parent_processes
        ).items():
            if "datasets" in process:
                process["datasets"] = [
                    ds for ds in process["datasets"] if ds in self.datasets
                ]

        # create payload -> what producer delivers it
        # will be used to check if cache is needed
        self.var_producer_map = {}
        for producer_name, producer_config in self.global_params.get(
            "payload_producers", {}
        ).items():
            columns_delivered = producer_config.get("columns")
            if columns_delivered:
                for col in columns_delivered:
                    self.var_producer_map[f"{producer_name}_{col}"] = producer_name

        self.weights_config = Config(
            "weights", self.config_path_order, ["weights.yaml"]
        )
        self.fs_dict = {}
        self.hists_ = None
        self.cmssw_env_ = None
        self.anaTupleFiles = {}
        self.processors_cache = {}
        self.fs_rucio_ = None
        # A booking plugin gives the regions: they fill the list `custom_regions` names, which the
        # analysis and FLAF read as before. Last, so that the plugin sees a complete setup.
        if self.hist_booking is not None:
            HistBooking.fill_regions(self.hist_booking, self)
        # The variables the booking plugin's cuts read (required_columns): stored in the histTuples,
        # and their AnalysisCache producers required, whether the flavour plots them or not.
        HistBooking.add_required_columns(self.hist_booking, self)

    def process_parent(self, process_name):
        """The process that process_name belongs to (listed meta-process or group), or None."""
        return self._process_parents.get(process_name)

    def process_ancestors(self, process_name):
        """process_name followed by its parent, the parent's parent, and so on."""
        ancestors = [process_name]
        while ancestors[-1] in self._process_parents:
            ancestors.append(self._process_parents[ancestors[-1]])
        return ancestors

    def original_process(self, process_name):
        """The first of process_ancestors(process_name) that phys_models.yaml lists, e.g. the
        meta-process of an expanded member or the group of a sub-process."""
        for process in self.process_ancestors(process_name):
            if self.phys_model.is_listed(process):
                return process
        raise RuntimeError(
            f"No ancestor of process '{process_name}' is listed in physics model '{self.phys_model.name}'."
        )

    def get_processors(self, process_name, stage, create_instances=False):
        """The processor entries of `process_name` for `stage`; with `create_instances`, also
        a new {name: instance} dict on every call, which the caller owns (mergeAnaTuples adds
        its 'ds' processor to it)."""
        key = (process_name, stage)
        if key not in self.processors_cache:
            if process_name in self.base_processes:
                process = self.base_processes[process_name]
            elif process_name in self.parent_processes:
                process = self.parent_processes[process_name]
            else:
                raise RuntimeError(
                    f"Process '{process_name}' not found in base processes."
                )
            all_processors = process.get("processors", {})
            stage_processors = []
            for entry in all_processors:
                if stage in entry["stages"]:
                    stage_processors.append(entry)
            self.processors_cache[key] = stage_processors
        stage_processors = self.processors_cache[key]
        if not create_instances:
            return stage_processors
        processors = create_processor_instances(
            self.global_params, stage_processors, stage
        )
        return stage_processors, processors

    def _create_fs_instance(self, path_or_paths):
        path_to_check = None
        if isinstance(path_or_paths, list):
            if not path_or_paths:
                raise ValueError("List of paths cannot be empty.")
            path_to_check = path_or_paths[0]  # Use the first to determine the FS type
        elif isinstance(path_or_paths, str):
            path_to_check = path_or_paths
        else:
            raise TypeError(
                f"Unsupported path type: {type(path_or_paths)}. Expected str or list of str."
            )

        if path_to_check.startswith("/"):
            return law.LocalFileSystem(base=path_to_check)
        cfg = self.global_params.get("WLCGFileSystem", {})
        if "crabLocalPathCacheValidity" in cfg:
            raise RuntimeError(
                "WLCGFileSystem.crabLocalPathCacheValidity is now jobPathCacheValidity: it "
                "applies to the jobs of both batch backends. Rename the key."
            )
        cache_validity = cfg.get("localPathCacheValidity", 600)
        verbose = cfg.get("verbose", 0)
        if on_batch_node():
            # A job reaches no cache server: it works from the snapshot its submission
            # shipped, for its whole life, so that it does not list what the driver knew.
            cache_validity = int(
                cfg.get("jobPathCacheValidity", max(cache_validity * 24, 86400))
            )
            fs = WLCGFileSystem(
                path_or_paths,
                local_path_cache_validity_period=cache_validity,
                verbose=verbose,
            )
            from FLAF.RunKit.law_gfal import apply_shipped_path_cache

            apply_shipped_path_cache(fs)
            return fs
        return WLCGFileSystem(
            path_or_paths,
            local_path_cache_validity_period=cache_validity,
            path_cache_server=local_path_cache_server(),
            verbose=verbose,
        )

    # A filesystem that is not configured falls back to another one, and every chain ends at
    # fs_default: the histograms are kept beside the histTuples unless fs_Hists says otherwise.
    FS_FALLBACKS = {"Hists": "HistTuple"}

    def fs_setting(self, fs_name):
        """The configured value fs_<fs_name> resolves to: its own, else its fallback's (then
        fs_default's); None if nothing is set."""
        while True:
            key = f"fs_{fs_name}"
            if key in self.global_params:
                return self.global_params[key]
            if fs_name == "default":
                return None
            fs_name = self.FS_FALLBACKS.get(fs_name, "default")

    def get_fs(self, fs_name, custom_paths=None):
        fs_instance = None

        if fs_name in self.fs_dict:
            return self.fs_dict[fs_name]

        if custom_paths is not None:
            try:
                fs_instance = self._create_fs_instance(custom_paths)
                self.fs_dict[fs_name] = fs_instance  # cache it
                return fs_instance
            except (TypeError, ValueError) as e:
                print(f"Error = {e}.")
                fs_instance = None

        if fs_instance is None:
            full_fs_name = f"fs_{fs_name}"
            if full_fs_name in self.global_params:
                param_value = self.global_params[full_fs_name]
                try:
                    fs_instance = self._create_fs_instance(param_value)
                except (TypeError, ValueError) as e:
                    print(f"Error = {e}.")
                    raise RuntimeError(
                        f"Invalid FS configuration for '{fs_name}' in global_params."
                    )
            else:
                if fs_name == "default":
                    raise RuntimeError(
                        f"No default file system defined in global_params or via custom_paths. "
                        f'Please define "fs_default" in your configuration or provide a custom_paths for "default".'
                    )
                fs_instance = self.get_fs(self.FS_FALLBACKS.get(fs_name, "default"))

            # if nothing works, nothing works
            if fs_instance is None:
                raise RuntimeError(f"Could not determine file system for '{fs_name}'.")
            self.fs_dict[fs_name] = fs_instance

            return self.fs_dict[fs_name]

    @property
    def fs_rucio(self):
        if self.fs_rucio_ is None:
            self.fs_rucio_ = WLCGFileSystem("rucio")
        return self.fs_rucio_

    @property
    def cmssw_env(self):
        if self.cmssw_env_ is None:
            flaf_cmssw = os.getenv("FLAF_CMSSW_BASE")
            self.cmssw_env_ = get_cmsenv(cmssw_path=flaf_cmssw)
            for var in [
                "HOME",
                "FLAF_PATH",
                "CORRECTIONS_PATH",
                "ANALYSIS_PATH",
                "ANALYSIS_DATA_PATH",
                "X509_USER_PROXY",
                "FLAF_CMSSW_BASE",
                "FLAF_CMSSW_ARCH",
                "PYTHONSAFEPATH",
                "LAW_CRAB_JOB_NUMBER",
                "CRAB_Id",
                "LAW_JOB_INIT_DIR",
                "LAW_JOB_HOME",
                "FLAF_SHIPPED_PATH_CACHE",
            ]:
                if var in os.environ:
                    self.cmssw_env_[var] = os.environ[var]
            # as env.sh sets for flaf_env: this environment starts empty
            self.cmssw_env_["TF_ENABLE_ONEDNN_OPTS"] = "0"
            # scram runtime (inside get_cmsenv) may still emit the submit-host AFS
            # CMSSW_BASE when ProjectRename failed on a CRAB worker. Force the
            # relocated release path so CMSSW-dependent models / includeLibTool resolve
            # inside the bundle, not /afs/...
            if flaf_cmssw and os.path.isdir(flaf_cmssw):
                self.cmssw_env_["CMSSW_BASE"] = flaf_cmssw
                self.cmssw_env_["FLAF_CMSSW_BASE"] = flaf_cmssw
            # Prepend overlay parents (if set) then ANALYSIS_PATH so `import FLAF`
            # / `import Corrections` match env.sh. Without this, CMSSW python
            # resolves the submodule copy and misses overlay-only modules.
            py_prefix = [self.ana_path]
            for env_key in ("FLAF_PATH", "CORRECTIONS_PATH"):
                overlay = os.environ.get(env_key)
                if overlay and os.path.isdir(overlay):
                    parent = os.path.dirname(os.path.abspath(overlay))
                    if parent and parent not in py_prefix:
                        py_prefix.insert(0, parent)
            py_prefix_str = ":".join(py_prefix)
            if "PYTHONPATH" not in self.cmssw_env_:
                self.cmssw_env_["PYTHONPATH"] = py_prefix_str
            else:
                self.cmssw_env_["PYTHONPATH"] = (
                    f"{py_prefix_str}:{self.cmssw_env_['PYTHONPATH']}"
                )
        return self.cmssw_env_

    @property
    def hists(self):
        if self.hists_ is None:
            self.hists_ = Config(
                "histograms", self.config_path_order, ["plot/histograms.yaml"]
            )
        return self.hists_

    @staticmethod
    def getGlobal(
        ana_path,
        era,
        law_run_version,
        custom_process_selection=None,
        custom_dataset_selection=None,
        custom_model_selection=None,
        customisations=None,
        user_custom_file=None,
    ):
        key = (
            ana_path,
            era,
            law_run_version,
            custom_process_selection,
            custom_dataset_selection,
            custom_model_selection,
            customisations,
            user_custom_file,
        )
        if key not in Setup._global_instances:
            Setup._global_instances[key] = Setup(
                ana_path,
                era,
                law_run_version,
                custom_process_selection=custom_process_selection,
                custom_dataset_selection=custom_dataset_selection,
                custom_model_selection=custom_model_selection,
                customisations=customisations,
                user_custom_file=user_custom_file,
            )
        return Setup._global_instances[key]

    def getAnaTupleFileList(self, dataset_name, remote_file):
        if dataset_name in self.anaTupleFiles.keys():
            return self.anaTupleFiles[dataset_name]
        else:
            with remote_file.localize("r") as f:
                with open(f.path, "r") as this_file:
                    json_dict = json.load(this_file)
                    dataset_dict = json_dict
                    self.anaTupleFiles[dataset_name] = dataset_dict
            return self.anaTupleFiles[dataset_name]


def merge_data_process(setup):
    """The process the data histograms are merged into (the data datasets are not in the
    datasets configuration)."""
    data_processes = setup.phys_model.processes(process_type="data")
    if len(data_processes) > 0:
        return setup.phys_model.base_processes(data_processes[0])[0]
    return "data"


def merge_process_of(setup, dataset_name):
    """The process a dataset's histograms are merged into: its base process's parent."""
    if dataset_name == "data":
        base_process_name = merge_data_process(setup)
    else:
        base_process_name = setup.datasets[dataset_name]["process_name"]
    return setup.base_processes[base_process_name]["parent_process"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FLAF era numbering")
    parser.add_argument(
        "--era-branch",
        nargs=2,
        metavar=("ERA", "LOCAL"),
        required=True,
        help="print the number of branch LOCAL of ERA in a workflow over several eras",
    )
    args = parser.parse_args()
    print(era_branch(args.era_branch[0], int(args.era_branch[1])))
