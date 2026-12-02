# Beyond Optimization: Benchmarking Quality-Diversity Algorithms for Counterfactual Explanations

<!-- Front matter for the ACM acmart template. Target venue: ACM Transactions on Evolutionary Learning and
Optimization (TELO), whose rules are summarized in README.md; the GECCO 2027 sigconf setup there was a trial.
Draft revised on 2026-11-29 after Mary's review (PR #4), and again on the same day for the current design, in which
the QD algorithms replace the selection of the genetic search of DiCE. Results, contributions and the closing
conclusion are left out until the paired statistics of the main run are done. -->

## Abstract

<!-- Current length: 251 words. GECCO allowed at most 200; check the TELO limit. No citations here. -->

Counterfactual explanations describe what would have to change in an input for a model to reach a different
decision. Most established methods, such as the gradient method of Wachter et al., DiCE and MOC, treat their
generation as an optimization problem. They return a single counterfactual or a small set, and when diversity is
sought it usually enters the objective as a penalty term. The solutions found tend to be variations of one change
strategy, and the gradient-based methods also require a differentiable model.

We apply quality-diversity (QD) algorithms to counterfactual generation by replacing the selection step of the
genetic search of DiCE, while its initialization, loss and crossover stay as they are. A QD algorithm returns a
repertoire of valid solutions that differ in behavior, and here the behavior of a counterfactual is the change
strategy it represents and the effort it requires. Four QD algorithms take the place of the original selection,
namely MAP-Elites, novelty search, novelty search with local competition and surprise search, together with a
combination of novelty and surprise. We compare them with
the genetic search as released, with a version in which two defects of its implementation are corrected, with two
controls that keep every valid candidate or remove selection altogether, and with a random search around the
instance. The comparison covers five tabular datasets (German Credit, Adult, HELOC, Give Me Some Credit and COMPAS)
and three model families (logistic regression, random forest and a shallow neural network), under a common budget of
model queries.

<!-- Results and closing conclusion: to be written once the paired statistics of the main run are done; the run
itself is complete (Mary's review, PR #4). -->

## CCS Concepts

<!-- Required by ACM for papers longer than two pages. Generate the CCSXML block and the \ccsdesc commands with the
ACM tool at https://dl.acm.org/ccs and paste them into the LaTeX source, never by hand. Candidates to look for in
the tool, not yet checked against the classification: a concept for genetic or bio-inspired algorithms, one for
search methodologies, and one for machine learning. -->

## Keywords

counterfactual, quality diversity, explainable artificial intelligence, evolutionary computation
