## 3 Method

<!-- Material moved here from the related work during Mary's review (PR #4). It is kept as it was in the first
draft and still has to be rewritten when this section is written, following the same style rules as the other
sections (no colons or dashes in running text, objective wording) and the format rules in README.md. The only changes
are the citations, now written with the keys of references.bib, the citation added for novelty search with local
competition, and American spelling. -->

<!-- From Related Work 2.1. Mary: the overview of the measures went to the introduction, and the detailed
explanation of the measures and constraints belongs here. -->

Two of these requirements deserve emphasis because they bear on the design choices in this work. Actionability is
not a property that can be read off the data: no column states that age is immutable or that a count of past
delinquencies cannot be reduced. It is a modeling decision, and two studies on the same dataset may legitimately
differ. We therefore document it per dataset as an explicit constraint table, and distinguish attributes that can
only increase, such as education, from attributes that record past events and cannot be reversed at all, such as
delinquency counts; treating the two alike would either discard valid strategies or produce counterfactuals that
ask the subject to undo the past. Plausibility matters for a different reason: \citet{laugel2019dangers} showed that
counterfactuals generated without regard for the data distribution may land in regions without support and explain
artifacts of the model rather than the phenomenon.

<!-- From Related Work 2.8 (quality diversity). Mary: the description of the QD algorithms belongs in the method;
the related work only reviews the state of the art. -->

Novelty search \cite{lehman2011abandoning} replaces the objective with the average distance of an individual to its
`k` nearest neighbors in a behavior space, keeping an archive of what has already been found. Novelty search with
local competition \cite{lehman2011nslc} adds a second objective under which each individual competes on
quality only against its behavioral neighbors, so that quality is preserved without collapsing diversity.
MAP-Elites \cite{mouret2015mapelites} discretizes the descriptor space into a grid and retains the best solution found in each cell, which yields
in one run a map of how quality varies across behaviors; CVT-MAP-Elites
\cite{vassiliades2018cvt} replaces the regular grid with centroids obtained by a centroidal Voronoi tessellation, which keeps the
number of cells fixed as the descriptor dimension grows. Surprise search \cite{gravina2019surprise}
rewards deviation from the behavior predicted from recent generations rather than deviation from behaviors
already visited, and combined with novelty improved both efficiency and robustness on deceptive tasks. \citet{pugh2016qd}
set out the family as a whole, and the pyribs library provides reference implementations.

What makes this family relevant here is not its optimization performance but its output type. A QD algorithm is
designed to return a set indexed by user-chosen characteristics, which is the same object an explanation of
available recourse strategies requires.

<!-- From Related Work 2.9 (benchmarks, implementations and evaluation measures). -->

CARLA \cite{pawelczyk2021carla} is the most complete catalog of counterfactual and recourse methods behind a
common interface, with datasets, trained models and an evaluation module reporting success rate, distance,
redundancy, yNN and constraint violations. Its practical limitation for new work is that the distribution has not
been updated since 2022 and requires a Python version that is no longer supported, and that most of its methods are
implemented only for differentiable models; FACE, for instance, is available there only for neural networks even
though the method itself needs no gradients. ReLax \cite{guo2024relax} reimplements a set of methods in JAX with a
vectorized benchmarking protocol and reports order-of-magnitude reductions in benchmarking time, at the cost of
explaining only models written in JAX. \citet{guidotti2024counterfactual} provides both a review and a benchmark over several datasets
and model families, and is the source we follow for metric definitions, including the mixed distance that
normalizes continuous attributes by the median absolute deviation and counts categorical mismatches.

Five of the six families of measures this work reports already have published definitions in that literature:
validity, proximity, sparsity, plausibility and actionability. Diversity is the exception. The counterfactual
literature measures it as an average pairwise distance within a returned set, which says nothing about how much of
the space of possible strategies the set spans; archive coverage and QD-score come instead from the
quality-diversity literature. Bringing the two together is part of what this work has to do, and the mismatch is
also why we report coverage normalized by the number of feasible cells, so that datasets whose grids differ in size
remain comparable.

<!-- From Related Work 2.10 (positioning). -->

Against this background, the present work sits in a specific place. It is not a new counterfactual method competing
on proximity, and it is not a QD contribution competing on archive quality. It asks whether the output type that QD
algorithms produce, a repertoire indexed by behavior, is the output type that counterfactual explanation needs,
and it tries to answer that question under a protocol in which the comparison with established methods is explicit
about what is and is not being held equal.
