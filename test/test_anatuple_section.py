#!/usr/bin/env python3
"""The `anaTuple` section of global.yaml: production parameters are read from it when it exists,
and from their top-level names otherwise. A production parameter at top level next to the
section, an unknown parameter or a section that is not a mapping is an error. Plain Python,
no ROOT."""

import importlib.util
import os
import sys
import unittest
from unittest import mock

flaf_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
flaf_parent = os.path.dirname(flaf_repo)
if flaf_parent not in sys.path:
    sys.path.insert(0, flaf_parent)

# FLAF.Common.Utilities (imported through Setup) imports ROOT at module level, which nothing here
# touches. Where ROOT is missing, a stand-in serves the import only and is withdrawn again.
_root_stand_in = None
if "ROOT" not in sys.modules and importlib.util.find_spec("ROOT") is None:
    _root_stand_in = sys.modules["ROOT"] = mock.MagicMock()

from FLAF.Common.Setup import (  # noqa: E402
    ANATUPLE_PARAMS,
    anaTupleParam,
    check_anaTuple_section,
)

if _root_stand_in is not None and sys.modules.get("ROOT") is _root_stand_in:
    del sys.modules["ROOT"]


class WithoutSection(unittest.TestCase):
    params = {
        "anaTupleDef": "AnaProd/anaTupleDef.py",
        "anaTuple_shift_invariant_columns": ["^LHE_"],
        "nEventsPerFile": {"data": 1_000_000},
    }

    def test_top_level_names(self):
        check_anaTuple_section(self.params)
        self.assertEqual(
            anaTupleParam(self.params, "definition"), "AnaProd/anaTupleDef.py"
        )
        self.assertEqual(
            anaTupleParam(self.params, "shift_invariant_columns"), ["^LHE_"]
        )
        self.assertEqual(
            anaTupleParam(self.params, "events_per_file"), {"data": 1_000_000}
        )

    def test_defaults(self):
        self.assertEqual(anaTupleParam(self.params, "merge_drop_columns", []), [])
        self.assertFalse(anaTupleParam(self.params, "use_cmssw_env", False))

    def test_section_only_parameters(self):
        # No top-level name: absent without the section, whatever the top level holds.
        params = dict(self.params, trigger_objects={"types": ["Mu"]})
        self.assertIsNone(anaTupleParam(params, "trigger_objects"))
        self.assertIsNone(anaTupleParam(params, "selection"))


class WithSection(unittest.TestCase):
    params = {
        "anaTuple": {
            "definition": "AnaProd/anaTupleDef.py",
            "shift_invariant_columns": ["^LHE_"],
            "trigger_objects": {"types": ["Ele", "Mu"]},
        },
        "era": "Run3_2022",
    }

    def test_section_names(self):
        check_anaTuple_section(self.params)
        self.assertEqual(
            anaTupleParam(self.params, "definition"), "AnaProd/anaTupleDef.py"
        )
        self.assertEqual(
            anaTupleParam(self.params, "trigger_objects"), {"types": ["Ele", "Mu"]}
        )
        self.assertEqual(anaTupleParam(self.params, "scheduling", {}), {})

    def test_top_level_name_next_to_section_raises(self):
        for name, old_name in ANATUPLE_PARAMS.items():
            if old_name is None:
                continue
            with self.subTest(old_name=old_name):
                params = dict(self.params, **{old_name: "x"})
                with self.assertRaisesRegex(
                    RuntimeError, f"{old_name} -> anaTuple.{name}"
                ):
                    check_anaTuple_section(params)

    def test_unknown_parameter_raises(self):
        params = {"anaTuple": {"definition": "x", "selections": {}}}
        with self.assertRaisesRegex(RuntimeError, "selections"):
            check_anaTuple_section(params)

    def test_not_a_mapping_raises(self):
        with self.assertRaisesRegex(RuntimeError, "mapping"):
            check_anaTuple_section({"anaTuple": ["definition"]})

    def test_unknown_name_in_accessor_raises(self):
        with self.assertRaises(KeyError):
            anaTupleParam(self.params, "anaTupleDef")


if __name__ == "__main__":
    unittest.main()
