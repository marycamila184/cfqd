# Beyond Optimization: Benchmarking Quality-Diversity Algorithms for Counterfactual Explanations

<!-- Front matter for the ACM acmart template (sigconf, double-anonymous review for GECCO 2027). The format rules and
the steps to move the text to Overleaf are in README.md in this folder. Draft revised on 2026-11-29 after Mary's
review (PR #4). Results, contributions and the closing conclusion are left out until the final grid with the four
QD algorithms has run. -->

## Abstract

<!-- GECCO 2027: at most 200 words, mandatory for full papers. Current length: 184 words. No citations here. -->

Counterfactual explanations describe what would have to change in an input for a model to reach a different
decision. Most established methods, such as the gradient method of Wachter et al., DiCE and MOC, treat their
generation as an optimization problem. They return a single counterfactual or a small set, and when diversity is
sought it usually enters the objective as a penalty term. The solutions found tend to be variations of one change
strategy, and the gradient-based methods also require a differentiable model.

We apply quality-diversity (QD) algorithms to counterfactual generation. A QD algorithm returns a repertoire of
valid solutions that differ in behavior, and here the behavior of a counterfactual is the change strategy it
represents and the effort it requires. We compare four QD algorithms (MAP-Elites, novelty search, novelty search
with local competition and surprise search) with DiCE, the gradient method of Wachter et al. and FACE, on five
tabular datasets (German Credit, Adult, HELOC, Give Me Some Credit and COMPAS) and three model families (logistic
regression, random forest and a shallow neural network), under a common budget of model queries.

<!-- Results and closing conclusion: to be written once the final grid with the four QD algorithms has run (Mary's
review, PR #4). -->

## CCS Concepts

<!-- Required by ACM for papers longer than two pages. Generate the CCSXML block and the \ccsdesc commands with the
ACM tool at https://dl.acm.org/ccs and paste them into the LaTeX source, never by hand. Candidates to look for in
the tool, not yet checked against the classification: a concept for genetic or bio-inspired algorithms, one for
search methodologies, and one for machine learning. -->

## Keywords

counterfactual, quality diversity, explainable artificial intelligence, evolutionary computation
