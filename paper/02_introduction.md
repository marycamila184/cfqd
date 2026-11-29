## 1 Introduction

<!-- Citations use the keys in references.bib. \citet gives "Author et al. [n]" and \cite gives "[n]" in the
numeric ACM style. -->

A counterfactual explanation of a model decision is a second input, close to the original, for which the model
produces a different and desired outcome. \citet{miller2019explanation} argues that contrastive explanations of this
kind are close to the way people explain events to one another, and \citet{wachter2018counterfactual} gave the
formulation that most of the later literature follows. In that formulation the counterfactual is the smallest change
to the input that flips the decision, found by minimizing a loss that combines the distance to the desired output
with the distance to the original point.

This formulation returns a single point, and the nearest change is not necessarily one that the affected person is
able to make. \citet{mothilal2020dice} argued that a diverse set of counterfactuals is more useful than a single one,
and built this argument into DiCE by adding a diversity term to the objective alongside validity and proximity.
Diversity then remains subordinate to the objective. The search still optimizes one scalar function, in which
diversity competes with proximity through a weight set by the user, and the set it returns is the one that minimizes
the weighted sum, which is not necessarily a set that spans the possible change strategies.

Besides validity, the literature asks that a counterfactual be proximate (close to the original instance under some
distance), sparse (changing few attributes), actionable (respecting which attributes the person can change and in
which direction) and plausible (lying in a region supported by the data) \cite{guidotti2024counterfactual,verma2024review}.
Plausibility matters because counterfactuals generated without regard for the data distribution may fall in regions
without support and explain artifacts of the model rather than the phenomenon \cite{laugel2019dangers}. Diversity, in
turn, is usually measured as a distance between the counterfactuals of the returned set
\cite{mothilal2020dice,laugel2023diversity}, which does not indicate how many distinct change strategies the set
contains.

Two features of counterfactual generation make quality-diversity (QD) algorithms a natural candidate for producing
such sets. First, validity is a step function of the model output. A candidate either crosses the decision boundary
or it does not, and before it crosses, an objective built on validity gives neither a gradient nor a ranking.
\citet{lehman2011abandoning} showed that objectives which give little information about the path to a solution can
lead search into dead ends, and that rewarding only the novelty of behavior can reach solutions that direct
optimization misses. The QD algorithms that followed combine this divergent search with local competition on quality
and return, from a single run, a repertoire of solutions organized by characteristics chosen by the user rather than
by the objective \cite{mouret2015mapelites,pugh2016qd}. Second, and more importantly for explanation, what a user
needs is often not the single optimal counterfactual but a view of the distinct strategies available, such as
changing income, changing credit history, or changing both by smaller amounts \cite{mothilal2020dice}. This is the
kind of output a QD algorithm produces \cite{mouret2015mapelites,zhou2025roadmap}. If the behavior descriptor records
which attributes changed and in which direction, each cell of the archive corresponds to one change strategy, and the
filled archive shows which strategies the model admits for an instance and what each one costs.

Among evolutionary methods, the closest to this idea is the multi-objective counterfactual method (MOC) of
\citet{dandl2020moc}, which treats validity, distance, sparsity and plausibility as separate objectives of an NSGA-II
run and returns a Pareto front. A Pareto front separates solutions by their objective values, whereas a QD archive
separates them by behavior descriptors defined independently of the objectives. Two counterfactuals with equivalent
objective values can therefore occupy different cells of a QD archive when they change different attributes, and
this is the distinction that an explanation of alternative strategies requires. In their roadmap on evolutionary
computation and explainable AI, \citet{zhou2025roadmap} review evolutionary approaches to counterfactual generation,
among them CERTIFAI, GeCo and MOC, and suggest QD algorithms as a future direction for showing a range of behaviors in
counterfactual examples. To our knowledge, no published work applies QD algorithms to counterfactual generation or
compares them with established counterfactual methods under a common protocol and a common budget of model queries.

In this paper we apply four QD algorithms to counterfactual generation, namely novelty search
\cite{lehman2011abandoning}, novelty search with local competition \cite{lehman2011nslc}, surprise search
\cite{gravina2019surprise} and MAP-Elites \cite{mouret2015mapelites}. Each individual is a point in the attribute
space, mutated only in mutable attributes and within documented valid ranges. Candidates that do not flip the
decision are not kept as counterfactuals, and among the valid ones quality decreases with the distance to the
original instance. The behavior of a counterfactual is described on two axes. The strategy axis records, for each
domain-defined group of attributes, whether the group increased, decreased or stayed unchanged, and the effort axis
records how many attributes changed and by how much. With $g$ groups the strategy axis has at most $3^g$ states, and
the mutability constraints make some of them unreachable.

All methods run in an open framework in which a common interface gives each method the same model wrapper and the
same counter of model queries. We compare the QD algorithms with DiCE \cite{mothilal2020dice} in its genetic and
random variants, the gradient method of \citet{wachter2018counterfactual} and FACE \cite{poyiadzi2020face}, on five
tabular datasets (German Credit, Adult, HELOC, Give Me Some Credit and COMPAS) and three model families (logistic
regression, random forest and a shallow neural network). Because the methods differ in how they use the query
budget, results are reported as curves over several budgets rather than at a single one. The counterfactuals of every
method, QD or baseline, are projected onto the same strategy-by-effort grid. We evaluate them on validity, proximity,
sparsity, redundancy, constraint violations and cost in queries and time, following the definitions of
\citet{guidotti2024counterfactual} and \citet{pawelczyk2021carla}, and on the coverage of the feasible cells of the
grid and the QD-score, which come from the QD literature \cite{mouret2015mapelites,pugh2016qd}.

<!-- Pending in the two paragraphs above (Mary's review, PR #4):
- MOC: add it to the baselines if the port (cfqd/methods/moc.py) is ready.
- Plausibility: add it to the list of measures once it is in cfqd/metrics.py (Vitor).
- Controlled simulation with known recourse paths: removed from this paragraph and from the findings. Describe it
  concretely here (what is simulated and how recall is measured) once its design is settled.
- Seeds, number of test instances, budgets, number of configurations and CPU time: fill in after the final grid.
- Double-anonymous review: do not name or link the repository here. The code goes in as anonymized supplementary
  material (GECCO 2027 expects source code). -->

<!-- Findings: to be rewritten as one paragraph once the final grid with the four QD algorithms has run (Mary's
review, PR #4). The text below is from the first draft and covers MAP-Elites only.

At the largest budget, the MAP-Elites archive covers 40.9% of the feasible cells of the strategy-by-effort grid,
against 6.0% for the best baseline, and it has the highest coverage in all 150 (dataset, model, seed) blocks. The
margin is between 11-fold and 30-fold on German Credit, Adult, HELOC and Give Me Some Credit, and 2.2-fold on
COMPAS, whose grid has only ten feasible cells because the dataset admits a single actionable group of attributes.
No method produced a counterfactual that violates the documented constraints, in any of the 700 configurations.
Validity is comparable. MAP-Elites finds at least one valid counterfactual for 97.7% of instances, Wachter for
98.5%, DiCE for roughly 94%, and FACE for 85.5%. The nearest counterfactual returned by MAP-Elites is nearer than
that of DiCE-genetic, Wachter and FACE in 99% of paired instances.

In the simulation, MAP-Elites recovers 0.66 of the planted paths at 10,000 queries against 0.34 for DiCE-genetic,
in every (model, seed) block, and it is the only method that regularly reaches the distant paths. Shuffling the
mapping between attribute groups and descriptor axes, which removes the alignment between the descriptor and the
planted structure, costs 0.07 of that recall. The advantage therefore does not depend entirely on a descriptor
chosen with knowledge of the answer.
-->

The rest of the paper is organized as follows. Section 2 reviews the methods for counterfactual generation and the
gap that QD algorithms address. Section 3 describes the QD algorithms, the behavior descriptor, the baselines, the
datasets and the evaluation measures. Section 4 presents the results, and Section 5 discusses them together with the
limitations of the study. Three limitations bear directly on how the results should be read. Coverage counts
occupied cells and therefore grows with the number of counterfactuals a method returns, which is one for Wachter and
FACE, at most ten for DiCE and possibly hundreds for a QD archive. For the QD algorithms that use a quality measure,
that measure is a function of the same distance used to report proximity, which favors them on proximity. Finally,
all methods receive the same ceiling of model queries but consume very different shares of it, and DiCE and FACE
also use predictions over the training data that the query counter does not charge.
