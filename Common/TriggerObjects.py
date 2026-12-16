"""Trigger objects stored in the anaTuple.

NanoAOD keeps every HLT trigger object in one collection, TrigObj, with an object id and a packed
integer of filter bits whose meaning depends on the object type and on the NanoAOD version. The
anaTuple stores instead one collection per object type (TrigObjEle, TrigObjMu, ...), with one
boolean array per filter bit under a readable name, so nothing downstream depends on the NanoAOD
version. config/trigger_object_bits.yaml names the bits of each NanoAOD version (the era's
nano_version); the producer checks that the descriptions in its input file (the title of the
TrigObj_filterBits branch) are the ones listed there.

Configured by `anaTuple.trigger_objects` in the analysis's global.yaml:

    anaTuple:
      trigger_objects:
        types: [Ele, Mu]
        fields: [pt, eta, phi]     # default; l1pt, l1pt_2, l2pt, l1iso, l1charge optional
"""

import os
import re

import yaml

# Object type in the anaTuple -> (NanoAOD TrigObj_id, class name in the NanoAOD description).
TYPES = {
    "Ele": (11, "Electron"),
    "Mu": (13, "Muon"),
    "Tau": (15, "Tau"),
    "Jet": (1, "Jet"),
    "FatJet": (6, "FatJet"),
    "Photon": (22, "Photon"),
    "BoostedTau": (1515, "BoostedTau"),
    "MET": (2, "MET"),
    "HT": (3, "HT"),
    "MHT": (4, "MHT"),
}
FIELDS = ("pt", "eta", "phi", "l1pt", "l1pt_2", "l2pt", "l1iso", "l1charge")
DEFAULT_FIELDS = ["pt", "eta", "phi"]
FLAF_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def collection_name(obj_type):
    return f"TrigObj{obj_type}"


def default_table_path():
    return os.path.join(FLAF_DIR, "config", "trigger_object_bits.yaml")


def load_bit_names(path=None):
    """{type: {nano_version: {bit: (name, description, selection)}}} of the bit-name table, after
    checking that names are valid column names, unique per version and type, and that one name
    means one CMSSW selection across versions."""
    path = path or default_table_path()
    with open(path) as f:
        raw = yaml.safe_load(f)

    def fail(message):
        raise RuntimeError(f"{path}: {message}")

    table = {}
    for obj_type, versions in raw.items():
        if obj_type not in TYPES:
            fail(f"unknown object type '{obj_type}'; known: {list(TYPES)}.")
        selection_of_name = {}
        name_of_selection = {}
        table[obj_type] = {}
        for nano_version, bits in versions.items():
            layout = {}
            for bit, entry in bits.items():
                where = f"{obj_type} {nano_version} bit {bit}"
                if not isinstance(bit, int) or not (
                    isinstance(entry, list)
                    and len(entry) == 3
                    and all(isinstance(x, str) for x in entry)
                ):
                    fail(
                        f"{where}: expected <bit>: [ <name>, <description>, <selection> ]."
                    )
                name, description, selection = entry
                if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", name):
                    fail(
                        f"{where}: '{name}' is not a valid column name (letters and digits)."
                    )
                if name in FIELDS:
                    fail(f"{where}: '{name}' is the name of a field.")
                if name in [n for n, _, _ in layout.values()]:
                    fail(f"{where}: '{name}' names two bits of {nano_version}.")
                if selection_of_name.setdefault(name, selection) != selection:
                    fail(
                        f"{where}: '{name}' names two selections, "
                        f"{selection_of_name[name]!r} and {selection!r}; a changed selection "
                        "needs a new name."
                    )
                if name_of_selection.setdefault(selection, name) != name:
                    fail(
                        f"{where}: the selection {selection!r} has two names, "
                        f"'{name_of_selection[selection]}' and '{name}'."
                    )
                layout[bit] = (name, description, selection)
            table[obj_type][nano_version] = layout
    return table


def parse_filter_bits_title(title):
    """{NanoAOD class: {bit: description}} from the title of a TrigObj_filterBits branch. Some
    bits have an empty description (FatJet bits 0 and 2)."""
    prefix = "extra bits of associated information:"
    if prefix not in title:
        raise RuntimeError(f"Unexpected TrigObj_filterBits description: {title!r}")
    text = title.split(prefix, 1)[1].strip()
    classes = {}
    for block in text.split("; "):
        block = block.strip().rstrip(";").strip()
        if not block:
            continue
        match = re.fullmatch(r"(.*) for ([A-Za-z]+)", block, re.S)
        if match is None:
            raise RuntimeError(f"Cannot parse TrigObj_filterBits block {block!r}")
        bits, nano_class = match.groups()
        entries = {}
        for entry in re.split(r", (?=\d+ =>)", bits):
            bit_match = re.fullmatch(r"(\d+) =>(.*)", entry.strip(), re.S)
            if bit_match is None:
                raise RuntimeError(f"Cannot parse TrigObj_filterBits entry {entry!r}")
            entries[int(bit_match.group(1))] = bit_match.group(2).strip()
        classes[nano_class] = entries
    return classes


def bit_names(title, table, types, nano_version):
    """{type: [(bit, name)]} in bit order. The input's descriptions of the bits of each type must
    be the ones the table lists for nano_version, bit by bit."""
    described = parse_filter_bits_title(title)
    versions = {v for layouts in table.values() for v in layouts}
    if nano_version not in versions:
        raise RuntimeError(
            f"trigger_object_bits.yaml has no bit names for nano_version '{nano_version}'; "
            f"it has {sorted(versions)}."
        )
    result = {}
    for obj_type in types:
        if obj_type not in TYPES:
            raise RuntimeError(
                f"Unknown trigger-object type '{obj_type}'; known: {list(TYPES)}."
            )
        _, nano_class = TYPES[obj_type]
        layout = table.get(obj_type, {}).get(nano_version, {})
        in_file = described.get(nano_class, {})
        listed = {bit: description for bit, (_, description, _) in layout.items()}
        if in_file != listed:
            differences = [
                f"bit {bit}: file {in_file.get(bit)!r}, table {listed.get(bit)!r}"
                for bit in sorted(set(in_file) | set(listed))
                if in_file.get(bit) != listed.get(bit)
            ]
            raise RuntimeError(
                f"The {obj_type} trigger-object bits of the input differ from the "
                f"{nano_version} bits of trigger_object_bits.yaml: {differences}. Either the "
                "era's nano_version does not describe the input, or the table lacks its version."
            )
        result[obj_type] = [(bit, layout[bit][0]) for bit in sorted(layout)]
    return result


def trigger_object_config(trigger_objects):
    """(types, fields) of the anaTuple.trigger_objects block."""
    if not isinstance(trigger_objects, dict):
        raise RuntimeError(
            "anaTuple.trigger_objects must be a mapping (types, fields)."
        )
    unknown = sorted(set(trigger_objects) - {"types", "fields"})
    if unknown:
        raise RuntimeError(f"Unknown anaTuple.trigger_objects keys {unknown}.")
    types = list(trigger_objects.get("types", []))
    if not types:
        raise RuntimeError("anaTuple.trigger_objects.types is empty.")
    unknown_types = [t for t in types if t not in TYPES]
    if unknown_types:
        raise RuntimeError(
            f"Unknown trigger-object types {unknown_types}; known: {list(TYPES)}."
        )
    fields = list(trigger_objects.get("fields", DEFAULT_FIELDS))
    unknown_fields = [f for f in fields if f not in FIELDS]
    if unknown_fields:
        raise RuntimeError(
            f"Unknown trigger-object fields {unknown_fields}; known: {list(FIELDS)}."
        )
    for required in ("pt", "eta", "phi"):
        if required not in fields:
            raise RuntimeError(
                f"anaTuple.trigger_objects.fields must include {required}."
            )
    return types, fields


def shift_invariant_pattern(types):
    return "^(" + "|".join(collection_name(t) for t in types) + ")_"


def define_trigger_objects(
    df, filter_bits_title, trigger_objects, nano_version, table=None
):
    """Define the per-type trigger-object columns on df. Returns (df, columns)."""
    types, fields = trigger_object_config(trigger_objects)
    names = bit_names(filter_bits_title, table or load_bit_names(), types, nano_version)
    import ROOT

    if not hasattr(ROOT, "trigger_objects"):
        header = os.path.join(FLAF_DIR, "include", "TriggerObjects.h")
        if not ROOT.gInterpreter.Declare(f'#include "{header}"'):
            raise RuntimeError(f"Failed to include {header}")
    columns = []
    for obj_type in types:
        obj_id, _ = TYPES[obj_type]
        coll = collection_name(obj_type)
        idx = f"__{coll}_idx"
        df = df.Define(idx, f"::trigger_objects::indicesOfType(TrigObj_id, {obj_id})")
        for field in fields:
            column = f"{coll}_{field}"
            df = df.Define(column, f"ROOT::VecOps::Take(TrigObj_{field}, {idx})")
            columns.append(column)
        for bit, name in names[obj_type]:
            column = f"{coll}_{name}"
            df = df.Define(
                column,
                f"::trigger_objects::filterBit(TrigObj_filterBits, {idx}, {bit})",
            )
            columns.append(column)
    return df, columns
