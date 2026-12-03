## 3 Method

<!-- Rewritten on 2026-11-29 for the current design, following the style rules of the other sections (no colons or
dashes in running text, objective wording, American spelling) and the format rules in README.md. Every number below
comes from the code at commit 98bf397 (cfqd/methods/dice.py, cfqd/descriptor.py, cfqd/evaluation.py, cfqd/models.py
and the YAML files in configs/). The paragraphs of the first draft that did not describe the method are kept in a
comment at the end of this file. -->

Every method compared in this work except the random search is a variant of the genetic search of DiCE
\cite{mothilal2020dice}, run inside its library (dice-ml, version 0.12). The variants share the initialization, the
loss and the crossover of that search and differ only in how the parents of each generation are selected and in which
candidates are kept and returned. This section describes the search as released, its two defects, the QD algorithms
that replace its selection, the behavior descriptor they use, the controls, and the protocol under which all of them
are evaluated.

### The genetic search of DiCE

The search returns $k = 10$ counterfactuals from a population of $10k = 100$ candidates. The initial population is
taken from the training points that the model predicts in the desired class. A k-d tree retrieves the nearest of them
to the original instance, and each retrieved point is projected onto the feasible region by resetting the attributes
that may not vary to the values of the instance. Each candidate is scored by the loss of DiCE, a hinge loss on the
model output for the desired class plus a proximity term and a sparsity term, each weighted by 0.2. The candidates are
ranked by this loss, the ten best pass unchanged to the next generation, and the other ninety are children of two
parents. Each attribute of a child is copied from the first parent with probability 0.4, from the second with
probability 0.4, and is otherwise mutated, which draws a new value from the range of the attribute if it may vary and
keeps the value of the instance if it may not. The search stops when the best loss has changed by less than a small
threshold for five consecutive generations while all ten elites are valid, or after 500 generations, and returns the
valid members among the ten best.

### Two defects and their correction

The implementation in version 0.12 departs from this description in two places. The mutation of a continuous
attribute draws from a uniform distribution whose lower and upper limits are both the lower bound of the attribute, so
every mutated value is that lower bound. A correction has been proposed in the library repository and has not been
merged at the time of writing. The parents, in turn, are drawn from the first half of the population after the
duplicate rows have been removed, and the function that removes them also sorts the rows lexicographically by their
attribute values. The parents therefore come from the half of the population with the smallest values of the first
attributes, and not from the half with the lowest loss, although the elites are taken correctly from the ranking by
loss. The corrected search draws mutated values over the whole range of the attribute, rounded to the decimal
precision of the attribute as the library does when it initializes at random, so that integer attributes stay integer,
and it draws the parents from the half of the population with the lowest loss.

### Quality-diversity selection

In the QD variants validity is a constraint. A candidate enters the population or the archive only if the model
assigns it to the desired class, that is, only if its hinge loss is zero, and among valid candidates quality is the
negative of the DiCE loss. Until a valid candidate exists, parents are drawn from the half of the population with the
lowest loss, as in the corrected search. Each generation then produces 100 children by the crossover of DiCE from two
parents drawn uniformly from the parent pool of the variant, using the corrected mutation.

MAP-Elites \cite{mouret2015mapelites} keeps an archive with one cell per combination of the strategy and effort axes
described below. A valid candidate competes only with the current occupant of its cell and replaces it when its quality
is higher, and the parents are drawn uniformly from the occupants of the archive. The variant returns every occupant.
A counterfactual that changes only attributes outside every group has no strategy, and it occupies cells of its own so
that it is not lost, as it would not be in the original search, but it does not count toward the coverage of the grid.

The other three algorithms do not see the grid and work on a continuous behavior vector, defined in the next
subsection. Novelty search \cite{lehman2011abandoning} replaces the objective with the novelty of a candidate, its mean
distance in behavior space to its $15$ nearest neighbors among the population and an archive of past behaviors. Each
generation, the 50 most novel candidates among the current population and the new valid children survive, and the
most novel new child is added to the archive. A child identical to a member of the population is not inserted again,
since a copy brings no new behavior and would crowd out diversity. Novelty search with local competition \cite{lehman2011nslc} adds a
second objective, the number of the 15 behavioral neighbors whose quality is lower than that of the candidate, and
selects the 50 survivors by non-dominated sorting on the two objectives, with crowding distance to break ties in the
last front. Surprise search \cite{gravina2019surprise} rewards deviation from the behavior predicted for the current
generation rather than from behaviors already visited. The behaviors selected in each generation are summarized by ten
centroids obtained with k-means, the centroids of the next generation are predicted by linear extrapolation from the
last two, and the surprise of a candidate is its distance to the nearest predicted centroid. Surprise search ranks the
candidates by surprise alone, and the combination of novelty and surprise ranks them by the mean of the two scores
after scaling each to the unit interval. These three variants return the archive together with the final population.

### Behavior descriptor

The attributes of each dataset are assigned to domain-defined groups, such as the attributes of the credit contract or
those of employment and income, and a few mutable attributes are deliberately left outside every group. The strategy
of a counterfactual records, for each group, whether it increased, decreased or stayed unchanged. The direction is the
sign of the net change of the numeric and ordinal attributes of the group, each normalized by its range, and a change
only in a nominal attribute, which has no direction, counts as an increase. With $g$ groups there are at most $3^g$
strategies. A group with no mutable attribute can only stay unchanged, and a group can decrease only if it has a
numeric or ordinal attribute that is free to move in both directions. The effort of a counterfactual is its distance
to the original instance, under the distance defined in the evaluation protocol, divided into five bins at 0.1, 0.25,
0.5 and 1.0. The continuous behavior vector used by the novelty-based algorithms has $2g + 1$ components, namely the
signed net change of each group, the fraction of the attributes of each group that changed, and the hyperbolic tangent
of the effort. The effort is bounded on purpose, because with an unbounded effort component novelty keeps rewarding
larger changes and the search drifts away from the instance.

### Controls and ablation

Two controls isolate the contribution of selection. The archive control runs the corrected search and returns every
valid candidate it evaluated, which tests whether a QD algorithm gains only by keeping its history. The no-selection
control keeps the initialization and the crossover of DiCE but draws the parents uniformly from the current
population, whatever their loss, and also returns every valid candidate, so that it differs from the archive control
only in selection. Outside DiCE, a random search draws neighbors of the instance that change between one and three
attributes under the same constraints, in batches of 50, and keeps every valid one. It asks whether sampling near the
instance is already enough, and it starts from a different place than DiCE, which starts from training points that
differ from the instance in most attributes.

The corrected search differs from the search as released in two ways, the corrections and the stopping rule, since
the corrected search runs until the query budget or the limit of 500 generations is reached. A two-by-two ablation
separates the two by running the search with and without the defects, each with and without the stopping rule. With
the defects and the stopping rule, our implementation reproduces the output of the library, up to the rounding of
the values that the library returns.

### Query budget

Every method queries the model through the same wrapper, which counts each distinct row once per explained instance,
since DiCE predicts its elites again in every generation. The predictions over the training data that the k-d tree of
DiCE needs are not charged, which treats the training labels as known. When the k-d tree returns too few distinct
candidates, the library fills the population with random points predicted one at a time until enough of them are
valid, which can spend the whole budget on datasets where valid points are rare, so this fill is capped at a fifth of
the remaining budget. When the budget runs out, every method returns what it holds at that moment. The library also
offers a post-processing step that moves each changed attribute back toward its original value, with a default
threshold of 0.1, which is switched off for every variant because the comparison concerns the search. Its effect is
measured separately, after the search. The ten counterfactuals that each selection rule picks are also evaluated
after a cleanup that undoes every change the model does not need. The changed attributes of each counterfactual are
tried from the costliest to the cheapest, each is set back to the value of the instance whenever the counterfactual
stays valid, and the passes repeat until no change can be undone. Every set measure is reported before and after this
cleanup, which tells how much of the diversity of a method comes from changes that are not needed. The cleanup is
broader than the step of the library, which only moves small changes of continuous attributes, and like that step it
does not draw on the query budget.

### Datasets, constraints and models

We use four tabular datasets of credit and income decisions and COMPAS, whose results are reported in the appendix.
COMPAS stays out of the main comparison because its descriptor barely varies. Its only actionable attributes are the
counts of past offenses, and they become actionable only under the reading of \citet{guidotti2024counterfactual}:
under a strict reading, where past offenses cannot be reversed, no attribute is actionable and the map is empty. Even
under that reading the attributes form a single group, so the strategy axis has 3 cells, against 27 and 81 in the
other datasets.
Table 1 lists them. Their versions and checksums are fixed in the repository. In Give Me Some Credit we remove the
rows whose monthly income is at most one (1.9% of the data), because in them the debt ratio, defined as debt divided
by income, becomes the absolute debt, which stretched its range to 1,782.

| Dataset | Source | Rows | Attributes | Favorable rate | Groups | Role |
| --- | --- | --- | --- | --- | --- | --- |
| South German Credit | UCI 522 | 1,000 | 20 | 70% | 4 | main |
| Adult | UCI 2 | 45,222 | 12 | 25% | 4 | main |
| HELOC | OpenML 45554 v2 | 9,871 | 26 | 48% | 4 | main |
| Give Me Some Credit | OpenML 45577 | 117,891 | 10 | 93% | 3 | main |
| COMPAS | ProPublica, actionability of \citet{guidotti2024counterfactual} | 6,172 | 9 | 54% | 1 | appendix |

Actionability is not a property that can be read off the data. No column states that age is immutable or that a count
of past delinquencies cannot be reduced, and two studies on the same dataset may legitimately differ. We therefore
document it per dataset as an explicit table of constraints. Each attribute is free, may only increase, records a past
event that cannot be reversed, is immutable, or is excluded from the search. The distinction between attributes that
can only increase, such as education, and attributes that record past events, such as delinquency counts, matters
because treating the two alike would either discard valid strategies or produce counterfactuals that ask the person
to undo the past. Attributes whose values in the training data are all integers are rounded in every method, so that
every method returns the same kind of values.

Each dataset is split into 70% for training and 30% for testing, stratified by class, with a different split for each
seed. The explained models are a logistic regression, a random forest of 100 trees with at least five samples per
leaf, and a neural network with two hidden layers of 32 and 16 units, trained with Adam and early stopping on a
validation split of 10% of the training data. All three use balanced class weights.

### Evaluation protocol

For each dataset, model and seed, the explained instances are 20 test rows that the model predicts in the unfavorable
class, and each method explains them at budgets of 500, 1,000, 2,000, 5,000 and 10,000 queries, each budget being an
independent run with the same seed. The distance between an instance $x$ and a counterfactual $c$ is the one of
\citet{guidotti2024counterfactual}, which normalizes numeric and ordinal attributes by the median absolute deviation
(MAD) over the training data and counts the nominal attributes that changed,

```latex
d(x, c) = \frac{1}{m} \left( \sum_{j \in N} \frac{|x_j - c_j|}{\mathrm{MAD}_j} + \left|\{ j \in C : x_j \neq c_j \}\right| \right),
```

where $m$ is the number of attributes, $N$ the set of numeric and ordinal attributes and $C$ the set of nominal ones.
Ordinal attributes are counted in levels, which assumes that the levels are equally spaced. We use the MAD rather
than the range because a range stretched by outliers makes large moves look cheap.

The methods return sets of very different sizes. The search as released returns at most ten counterfactuals, while
MAP-Elites returns one per occupied cell and the archive control and the random search return every valid candidate.
Every set measure is therefore computed on the same ten counterfactuals of each method, chosen by three rules. The
first takes the counterfactual closest to the instance and then, repeatedly, the one farthest from those already
chosen, which favors large sets on diversity. The second takes the ten closest to the instance, and the third the ten
with the lowest DiCE loss, the criterion of DiCE itself. A result is claimed only when it holds under all three rules.
We report the measures of \citet{guidotti2024counterfactual}. Validity and actionability are taken on the whole
returned set, because the ten are chosen among the valid counterfactuals. Validity is the share of the returned
counterfactuals that the model assigns to the desired class, together with the share of instances for which at least
one was found, and actionability is the number of violated constraints, which was zero for every method. The other
measures are taken on the ten. Dissimilarity is the mean distance to the instance, the mean number of changed
attributes and the mean DiCE loss. Implausibility is the mean distance to the nearest training point of the desired
class, diversity is the mean pairwise distance among the ten together with the count diversity of DiCE, the mean
fraction of attributes that differ between two counterfactuals, and runtime is measured in seconds. As secondary measures we report the coverage of the feasible cells of the
strategy-by-effort grid, also with the groups reassigned at random, the number of distinct strategies among the ten,
which counts how many change strategies the set offers but relies on the same groups as the grid, the redundancy of
CARLA \cite{pawelczyk2021carla}, the number of changed attributes that could return to the value of the instance
without losing the desired class, and the local outlier factor and the yNN measure of CARLA \cite{pawelczyk2021carla} as further checks of plausibility. Among the QD variants only, we
also report the QD-score, the sum over the occupied cells of the quality $1/(1 + d(x, c))$. It grows with the size of
the returned set, so it does not compare the QD variants with the genetic search, which returns at most ten
counterfactuals, or with the controls.

Each variant of DiCE is compared with the corrected search and with the no-selection control in paired tests over the
blocks formed by a dataset and a model, with the seeds averaged within each block and the Holm correction across the
comparisons, and a Friedman test summarizes the ranking of all methods.

<!-- Pending in this section:
- Table 1 caption. (COMPAS stays in the appendix: decided 2026-12-03.)
- Discriminative power: add to the measures once it is implemented (Vitor).
- Post-hoc cleanup: described in "Query budget"; the results section reports every set measure before and after.
- Statistics: confirm the tests once the script exists (Vitor).
- Generative AI in the research: under the ACM Policy on Authorship, AI used in the research process (code,
  analysis, figures) is reported as part of the methodology, in this section. Claude was used to write and review
  code and to analyze results; write that paragraph before submission. -->

<!-- Material of the first draft that does not describe the method. Kept here, as Marcelo wrote it, in case part of
it goes back to the introduction or the related work.

CARLA \cite{pawelczyk2021carla} is the most complete catalog of counterfactual and recourse methods behind a
common interface, with datasets, trained models and an evaluation module reporting success rate, distance,
redundancy, yNN and constraint violations. Its practical limitation for new work is that the distribution has not
been updated since 2022 and requires a Python version that is no longer supported, and that most of its methods are
implemented only for differentiable models; FACE, for instance, is available there only for neural networks even
though the method itself needs no gradients. ReLax \cite{guo2024relax} reimplements a set of methods in JAX with a
vectorized benchmarking protocol and reports order-of-magnitude reductions in benchmarking time, at the cost of
explaining only models written in JAX. \citet{guidotti2024counterfactual} provides both a review and a benchmark over
several datasets and model families, and is the source we follow for metric definitions, including the mixed distance
that normalizes continuous attributes by the median absolute deviation and counts categorical mismatches.

Five of the six families of measures this work reports already have published definitions in that literature:
validity, proximity, sparsity, plausibility and actionability. Diversity is the exception. The counterfactual
literature measures it as an average pairwise distance within a returned set, which says nothing about how much of
the space of possible strategies the set spans; archive coverage and QD-score come instead from the
quality-diversity literature. Bringing the two together is part of what this work has to do, and the mismatch is
also why we report coverage normalized by the number of feasible cells, so that datasets whose grids differ in size
remain comparable.

MAP-Elites \cite{mouret2015mapelites} discretizes the descriptor space into a grid and retains the best solution
found in each cell, which yields in one run a map of how quality varies across behaviors; CVT-MAP-Elites
\cite{vassiliades2018cvt} replaces the regular grid with centroids obtained by a centroidal Voronoi tessellation,
which keeps the number of cells fixed as the descriptor dimension grows. \citet{pugh2016qd} set out the family as a
whole, and the pyribs library provides reference implementations.

Against this background, the present work sits in a specific place. It is not a new counterfactual method competing
on proximity, and it is not a QD contribution competing on archive quality. It asks whether the output type that QD
algorithms produce, a repertoire indexed by behavior, is the output type that counterfactual explanation needs,
and it tries to answer that question under a protocol in which the comparison with established methods is explicit
about what is and is not being held equal.
-->
