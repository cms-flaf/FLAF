# Kinematic variations

Kinematic variations are the shifts of the reconstructed objects and of MET (energy scales and
resolutions). By default the anaTuple producer makes every one of them and stores one tree per
variation. The `kinematic_variations` block of the analysis `global.yaml` moves the computation of
selected sources to the analysis stages, so that the anaTuple stores fewer trees.

```yaml
kinematic_variations:
  compute: [Central, JES_Total]   # computed downstream
  store: consumed                 # all (default) | consumed
  interface: Analysis/variations.py
```

| Key | Content |
|---|---|
| `compute` | Sources computed at `AnalysisCacheTask` and `HistTupleProducerTask` from the central tree. `Central` is allowed; every other entry must be a shape source of `weights.yaml`. |
| `store` | Which sources the producer writes: `all`, or `consumed` (Central and the shape sources of `weights.yaml` that are not computed). |
| `interface` | Variation interface module, relative to the analysis directory. Default: the standard interface. |

Without the block nothing is computed downstream and every variation is stored.

The kinematic corrections (`Corrections.kinematic_corrections`: `tauES`, `eleES`, `JEC`, `JER`,
`muScaRe`, `metUnclustered`, `fatjet_mass`) compute the variations, so with a non-empty `compute` they are applied
at `AnalysisCache` and `HistTuple` too, through their `stages`:

```yaml
corrections:
  JEC: { stages: [ AnaTuple, AnalysisCache, HistTuple ] }
  JER: { stages: [ AnaTuple, AnalysisCache, HistTuple ], apply_jet_horns_fix: true }
```

`AnalysisCacheProducer` and `HistTupleProducer` stop if `compute` is non-empty and a kinematic
correction misses their stage. The `fatjet_mass` resolution smearing of AK8 jets without a generator reference is
seeded by the event and the position of the jet in the FatJet collection: a variation interface keeps
the NanoAOD FatJet collection unfiltered and in its order, as the standard interface does. A configuration with its own `corrections` block per era sets the
stages in each of them.

## Production

`AnaTupleFileTask` passes the stored sources to the producer (`--uncertainties`); Central is always
written. For a data file whose Central is computed downstream, the bad-MET filter
(`badMET_flag_runs`) cannot run at production, since it reads the corrected jets and MET: the
production lets those runs pass, and `HistTupleProducer` applies the filter on the computed Central.
The record (below) notes the waived runs. A later `HistTupleProducer` job stops if it reads such a data
file with Central from the file (nothing would apply the filter), or if its `badMET_flag_runs` differ
from the waived ones.

When Central is computed downstream, the analysis selects its objects downstream: a correction that
reads them (`Corrections.object_dependent_corrections`: the lepton, tau, trigger, b-tag, pileup-jet-ID
and fat-jet scale factors, the DY weights, `bosonicRecoil`) must not be applied at `AnaTuple`, and
the producer stops if one is.

When the block is set, the central output carries the record `variation_config`: a `TNamed` with a
JSON title holding the kinematic corrections of the production (Corrections `kinematicRecord()`,
with the `met_type`), the stored variations and the waived bad-MET runs. The fuse step keeps it, and
`AnaTupleMergeTask` copies it into every output. The merge stops, before merging any tree, if the
inputs disagree apart from the payload paths (each job has its own directory) or only some of them
have the record. It is readable from PyROOT:
`ROOT.TFile.Open("anaTuple_0.root").Get("variation_config").GetTitle()`.

## Downstream stages

`AnalysisCacheProducer` and `HistTupleProducer` compute every listed source from the central tree
with the variation interface. The caches of a computed variation are attached as friends of the
central tree and must have the same number of rows.

- `HistTupleProducer` computes the variations in one event loop with implicit multithreading
  (`--nThreads`, set to the `n_cpus` of the task). Multithreading is off with `--nEvents`.
- `AnalysisCacheProducer` runs one dataframe per variation. A payload producer runs on the events
  the analysis selects in that variation (`GetDfw`); the cache is then written with one row per
  event of the anaTuple tree the variation comes from, in its order, so that it matches the anaTuple
  by row. Events outside the selection get `FullEventId` 2^64−1 and NaN (floating point), -1
  (integer) or false; `HistTupleProducer` stops if it selects such an event (a cache made for
  another selection). Caches are written with LZMA level 9, so the unfilled rows take little space.
- Corrections that read reconstructed objects (weights, the bosonic recoil) have to be applied at
  `HistTuple`, since nothing computed them at production.
- Sources that are not computed are read from the file. If the job mixes computed and stored values,
  the `variation_config` record of the file must agree with the kinematic corrections the job
  applies.

## The variation interface

The interface is a module with the functions

| Function | Role |
|---|---|
| `prepare(df, *, corrections, setup, isData) -> df` | Optional. Once, on the dataframe all computed variations branch from. |
| `apply(df, source, scale, *, computed, corrections, setup, isData) -> df` | Per variation, Central included. |
| `input_columns(*, corrections, setup, isData) -> [columns]` | Optional. The columns `prepare` and `apply` read; a missing one stops the job before the loop. |

The standard interface (`FLAF/Common/KinematicVariations.py`) applies the kinematic corrections of
Corrections to the NanoAOD branches that the anaTuple keeps.

## Checking the closure

Whether the anaTuple keeps all events and objects that a computed variation could select cannot be
seen from the code. `FLAF/run_tools/check_variation_closure.py` runs `HistTupleProducer` twice on one
anaTuple that stores the variations, once reading them and once computing them, and compares the
trees column by column by `FullEventId`:

```bash
python3 FLAF/run_tools/check_variation_closure.py --era Run3_2022EE --dataset TTto2L2Nu \
    --inFile anaTuple_0.root --compute JES_Total,JER --workDir closure
```

The report is `closure.json` in the work directory; the exit code is 1 beyond the tolerances. Stored
shifts keep an 8-bit mantissa, so values agree within about 0.4 % of the shift. Both runs read the
same caches (`--cacheFiles`), so columns that come from a cache are not checked: produce the caches of
each mode to cover them.

Errors of this feature are listed in [Troubleshooting](../troubleshooting.md#kinematic-variations).
