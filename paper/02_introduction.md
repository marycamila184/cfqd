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
\cite{gravina2019surprise} and MAP-Elites \cite{mouret2015mapelites}, together with a combination of novelty and
surprise. Rather than building a new generator around
each of them, we take the genetic search of DiCE \cite{mothilal2020dice} as it is implemented in its library and
replace only the step that selects the parents of each generation. The initialization from the nearest training
points of the desired class, the loss that combines validity, proximity and sparsity, and the crossover stay as they
are, so any difference in the returned counterfactuals comes from the selection. In the QD variants a candidate
enters the population or the archive only if it flips the decision, and among the valid candidates quality is the
negative of the DiCE loss. The behavior of a counterfactual is described on two axes. The strategy axis records, for
each domain-defined group of attributes, whether the group increased, decreased or stayed unchanged, and the effort
axis records how far the counterfactual is from the original instance. With $g$ groups the strategy axis has at most
$3^g$ states, and the mutability constraints make some of them unreachable.

Working inside the library also exposed two defects of its genetic search (version 0.12). The mutation of continuous
attributes always sets the attribute to its lower bound, and the parents are drawn from the first half of a
population sorted lexicographically by attribute values rather than by loss. We therefore report the search as released and a version
with both defects corrected, and a factorial ablation separates the effect of the corrections from that of the rule
that stops the search once its best loss stops improving. Two controls isolate the role of selection. The first
keeps the corrected search and returns every valid candidate it evaluated, which tests whether a QD algorithm gains
only by keeping its history, and the second draws parents uniformly from the population, which gives the floor of
the comparison. A random search around the instance, outside DiCE, tests whether sampling near the instance is
already enough. Every method uses the same model wrapper and the same counter of model queries, on five tabular
datasets (German Credit, Adult, HELOC, Give Me Some Credit and COMPAS) and three model families (logistic regression,
random forest and a shallow neural network), and results are reported over several query budgets. Since the methods
return sets of different sizes, every set measure is computed on the same ten counterfactuals of each method, chosen
by three rules, and a result is claimed only when it holds under all three. We report the measures defined by
\citet{guidotti2024counterfactual}, namely validity, dissimilarity, implausibility, actionability, diversity and
runtime, and as secondary measures the number of distinct change strategies among the ten and the coverage of the
feasible cells of the strategy-by-effort grid, which comes from the QD literature \cite{mouret2015mapelites,pugh2016qd}. The QD-score is reported only among the QD variants.

<!-- Pending in the two paragraphs above (Mary's review, PR #4, and the redesign of 2026-11-29):
- MOC: second base method in phase 2, replacing the selection of its NSGA-II in the same way.
- Discriminative power, the last measure of Guidotti: add it once it is implemented (Vitor).
- Controlled simulation: removed on 2026-11-29 and a redesign dropped on 2026-11-30. On 2026-12-02 the five geometries
  of Vitor's PDF came back as a separate experiment (simulation/, results/simulation/), with the same grid and
  measures plus a global-optimum oracle. Whether it enters the paper (and where: a section or the appendix) is still
  to decide; the text above does not mention it yet.
- Seeds, number of test instances, budgets, number of configurations and CPU time: the main run is complete
  (results/main), so fill these in from it; the 2x2 ablation ran on 2026-12-03 (1,800 configurations in all).
- Generative AI: under the updated ACM Policy on Authorship, AI used only to help write the text no longer has to be
  disclosed, but the authors remain responsible for every claim and citation. AI used in the research itself (code,
  analysis, figures) is reported in the method (Section 3).
- Anonymity: TELO uses double-blind review. Do not name or link the repository here. The code goes in as an
  anonymized reproducibility artifact (for example on Zenodo). -->

<!-- Findings: one paragraph once the paired statistics of the final grid are done. The numbers of the first draft
came from the earlier design (MAP-Elites against DiCE, Wachter and FACE) and no longer apply. They are in the git
history of paper/02_introduction.md. -->

The rest of the paper is organized as follows. Section 2 reviews the methods for counterfactual generation and the
gap that QD algorithms address. Section 3 describes the genetic search of DiCE and its two defects, the QD algorithms
that replace its selection, the behavior descriptor, the controls, the datasets and the evaluation protocol. Section
4 presents the results, and Section 5 discusses them together with the limitations of the study. Three limitations
bear directly on how the results should be read. The search as released stops once its best loss is stable, after a
few hundred queries, while every other variant uses the whole budget, so the budget is a common ceiling rather than
a common expenditure for that method, and the ablation measures what the stopping rule costs. Coverage of the
strategy-by-effort grid favors MAP-Elites, which searches on that same grid, and is therefore reported only as a
secondary measure. Finally, the initialization of DiCE uses predictions over the training data that the query
counter does not charge, which applies to every variant alike but not to the random search.
