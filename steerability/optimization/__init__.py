"""Search over steering pipelines under accuracy constraints, with certification on held-out items.

A `Study` defines the search space (a template per structure, which `structures` expands from optional and
exclusive controls), the behavior benchmark to maximize, the capability benchmarks whose accuracy must stay within a
margin of the unsteered model, and the split of every benchmark's items into a search pool and a held-out pool.
`check_space` gives the structures of a space that a protocol's backend cannot run, and `advise_space` what published
findings say about its ranges. `Resources` records each dataset of a study with the benchmark items it was drawn from,
which gives the study's fit items, and `check_resources` gives the data arguments of a space that the record does not
contain. The subpackages are layered:

- `measurement`: pools, the statistics of paired differences, and the evidence decisions are made on.
- `evaluation`: the plan, stages, calibration, and confirmation of a candidate, the archive of results, the
  `StudySession` (the one entry to evaluation), and the `EvaluationService` that serves a session over a socket.
- `search`: the search engines (the grid, random, and agent proposers, and `OpenEvolveEngine` with the `optimize`
  extra), the initial population of an engine, and `run_study`, which runs a study's search phases on one session.
- `release`: certification of the finalists on the held-out items and the bundles of certified points.

The `findings` subpackage contains published results about the values of a control's arguments (`LoRACapacity`) and
the channel through which they speak about a template. A finding reads templates, the base model, and fit data, and
no benchmark item, evidence, or archive.
"""
from steerability.optimization.measurement.pools import PoolSplit, split_items
from steerability.optimization.resources import Resource, Resources, check_resources
from steerability.optimization.space import Slot, advise_space, check_space, one_of, optional, structures
from steerability.optimization.study import Candidate, Constraint, Settings, Study, StudyError, StudyInfeasibleError

__all__ = [
    "Candidate",
    "Constraint",
    "PoolSplit",
    "Resource",
    "Resources",
    "Settings",
    "Slot",
    "Study",
    "StudyError",
    "StudyInfeasibleError",
    "advise_space",
    "check_resources",
    "check_space",
    "one_of",
    "optional",
    "split_items",
    "structures",
]
