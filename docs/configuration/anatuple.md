# The `anaTuple` section

The parameters of the anaTuple production are grouped in the `anaTuple:` section of the analysis
`global.yaml`:

```yaml
anaTuple:
  definition: AnaProd/anaTupleDef.py
  events_per_file: { data: 1000000, backgrounds: 200000, signals: 100000 }
  use_cmssw_env: false
  scheduling: { probe_enabled: true }
  merge_drop_columns: ["^tmp_"]
  shift_invariant_columns: ["^weight_(gen|xs)$"]
  trigger_objects: { types: [Ele, Mu], fields: [pt, eta, phi] }
  selection: { ... }
```

| Key | Content |
|---|---|
| `definition` | Analysis anaTuple definition module, relative to the analysis directory. |
| `events_per_file` | Events per merged anaTuple file, per process group (default 1 000 000 for data, 100 000 otherwise). |
| `use_cmssw_env` | Run the producer inside CMSSW. |
| `scheduling` | How `AnaTupleFileTask` branches are composed into jobs, see [`anaTuple_scheduling`](user-custom.md#anatuple_scheduling). |
| `merge_drop_columns` | Regular expressions of the columns the merge leaves out. |
| `shift_invariant_columns` | Regular expressions of the columns no shift changes, see [`AnaTupleFileTask`](../reference/tasks.md#anatuplefiletask). |
| `trigger_objects` | [Trigger objects](#trigger-objects) stored per object type. |
| `selection` | [Preselection](#selection) applied at production. |
| `gen_particles` | [Pruning of the stored GenPart collection](#generator-particles). |

An analysis without the section keeps the first six parameters at top level, under the names
`anaTupleDef`, `nEventsPerFile`, `use_cmssw_env_AnaTupleProduction`, `anaTuple_scheduling`,
`anaTupleMerge_drop_columns` and `anaTuple_shift_invariant_columns`; `trigger_objects` and
`selection` exist in the section only. With the section present, none of these top-level names may
remain: the loader stops with `move them into it`, and also on an unknown key in the section or a
section that is not a mapping. The pages of this guide name a parameter by its section key.

## Trigger objects

NanoAOD keeps all HLT trigger objects in the collection `TrigObj`, with the filter bits packed in
one integer whose meaning depends on the object type and the NanoAOD version. With
`anaTuple.trigger_objects` the anaTuple stores one collection per object type instead:

```yaml
anaTuple:
  trigger_objects:
    types: [Ele, Mu, Tau]          # Ele, Mu, Tau, Jet, FatJet, Photon, BoostedTau, MET, HT, MHT
    fields: [pt, eta, phi, l1pt]   # default pt, eta, phi; also l1pt, l1pt_2, l2pt, l1iso, l1charge
```

For every type the columns are `TrigObj<Type>_<field>` and one boolean array
`TrigObj<Type>_<BitName>` per filter bit. The trigger objects are the same in every variation: they
are stored in the central tree only (the producer adds the collections to the shift-invariant
columns).

The names of the bits are listed in `FLAF/config/trigger_object_bits.yaml`, by object type and by
the `nano_version` of the era (`v12`, `v14` for the HLepRare skim, `v15`):

```yaml
Ele:
  v15:
    1: [ WPTight, "1e (WPTight)", "filter('hltEle*WPTight*TrackIsoFilter*')" ]
```

Each entry is `[name, NanoAOD description, CMSSW selection]`. The producer reads the descriptions
from the title of the input's `TrigObj_filterBits` branch and requires them to equal the table's for
the era's `nano_version`, bit by bit.

One name means one CMSSW selection, in every version; a test (`test/test_trigger_objects.py`)
enforces it. A filter whose selection changed gets a new name, even when its description did not
change. A description that changed while the selection stayed the same keeps the name.

To support a new NanoAOD version:

1. Read the descriptions of the input's `TrigObj_filterBits` title and the selections of
   `PhysicsTools/NanoAOD/python/triggerObjects_cff.py` of the CMSSW release that produced it.
2. Add a block for the version to every object type of `trigger_object_bits.yaml`, reusing the name
   of every bit whose selection is unchanged.
3. Run `test/test_trigger_objects.py`.

### Matching a trigger leg to a collection

A leg of an entry in `triggers.yaml` is matched to NanoAOD's `TrigObj` by default. With
`online_obj.collection` it is matched to a named collection, whose cuts name its columns:

```yaml
legs:
  - offline_obj: { type: Muon, cut: v_ops::pt(Muon_p4) > 25 }
    online_obj:
      collection: TrigObjMu
      cuts:
        - cut: TrigObjMu_WPTight
    doMatching: True
```

The collection needs `pt`, `eta` and `phi`; otherwise the job stops with `Trigger objects … are not
in the input`.

## Selection

`anaTuple.selection` defines the preselection of the production:

```yaml
anaTuple:
  selection:
    cuts:                                 # named cuts
      two_muons: "nMuonLoose >= 2"
      active_triggers: true               # OR of the HLT paths of the active triggers
    apply:                                # first matching rule wins
      - match: { process_group: signals }
        cuts: []
      - match: { process_group: [data, backgrounds], dataset: "DY*" }
        cuts: [two_muons, active_triggers]
```

A rule has exactly the keys `match` and `cuts`. `match` keys are `process_group` (`data`, `signals`,
`backgrounds`), `process` and `dataset`, a name or a list of names; a dataset name may be a
shell-style pattern. All keys of `match` must match. A sample that matches no rule is an error. The
helpers are in `FLAF/Common/AnaTupleSelection.py` (`selection_cuts`, `active_trigger_paths`,
`define_active_trigger_or`); the analysis `AnaProd` code applies the cuts.

The active triggers are those of the `triggers` block of `global.yaml`. In data a path missing from
a file counts as false; in MC it is an error. A dataset that sets `applyTriggerFilter` is refused
while the selection is set: the dataset gets a rule of its own instead.

## Generator particles

`gen_particles` prunes the GenPart collection the anaTuple stores, with the keep/drop rules of CMSSW's
GenParticlePruner, applied in order:

```yaml
anaTuple:
  gen_particles:
    - "drop *"
    - "+keep (abs(GenPart_pdgId) == 11 || abs(GenPart_pdgId) == 13 || abs(GenPart_pdgId) == 15) && GenPart_isPrompt && GenPart_isFirstCopy"
    - "keep++ (abs(GenPart_pdgId) == 11 || abs(GenPart_pdgId) == 13 || abs(GenPart_pdgId) == 15) && GenPart_isPrompt && GenPart_isFirstCopy"
```

| Rule | Particles |
|---|---|
| `keep <selection>`, `drop <selection>` | those the selection accepts |
| `+keep`, `+drop` | ... and their mothers |
| `++keep`, `++drop` | ... and all their ancestors |
| `keep+`, `drop+` | ... and their daughters |
| `keep++`, `drop++` | ... and all their descendants |

A selection is `*` or a C++ expression on the GenPart columns, evaluated for all particles at once; the
bits of `GenPart_statusFlags` are available as boolean columns (`GenPart_isPrompt`,
`GenPart_isHardProcess`, `GenPart_fromHardProcess`, `GenPart_isFirstCopy`, `GenPart_isLastCopy`, ...).
The mother index of a kept particle points to its nearest kept ancestor. A stored index into GenPart of
another collection (`Electron_genPartIdx`, `Muon_genPartIdx`, ...) points to the same particle in the
pruned collection, or is -1 if that particle was dropped. `Tau_genPartIdx` and `boostedTau_genPartIdx`
cannot be stored with the pruning: for a tau matched to a visible tau only they index GenVisTau, with the
same `genPartFlav` as a GenPart match, so the production stops; store `Tau_genPartFlav` (and GenVisTau)
instead. Only the stored columns are pruned, and only in MC: everything the production computes from
GenPart sees the full collection.

Code that reads the stored GenPart downstream must give the same result on the pruned collection as on
the full one. A rule set that keeps every tau descendant, each charged lepton with its mother, and the
first copy (with its mother) and last copy (with its decay products) of tops, W, Z, H and X reproduces
FLAF's generator leptons, the TT decay identification and the HH→bbWW signal chain exactly in 2022
TT and signal samples, with 25 instead of 51 particles per event (the HH_bbWW configuration for the
kinematic-variations anaTuples). The Corrections `fatjet_mass` variations, computed downstream, also read
GenPart: the tops, W, Z and H, their quark daughters, and the mother chain from a top's W to the top.
Before configuring both, check the rule set with `run_tools/check_variation_closure.py --compute JMS,JMR`
on a TT and a signal file.

