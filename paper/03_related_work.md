## 2 Related Work

<!-- Citations use the keys in references.bib. \citet gives "Author et al. [n]" and \cite gives "[n]" in the
numeric ACM style. -->

Methods for counterfactual generation are usually grouped by the way they search for the counterfactual
\cite{guidotti2024counterfactual,verma2024review}. We review six families in turn, namely gradient-based,
latent-space, model-specific, instance-based, constraint-based and evolutionary methods. For each family we note
whether it needs access to the internals of the model and whether it returns one counterfactual or a set of
alternatives, since these are the two points on which QD algorithms differ from most existing methods.

The first family relies on gradient-based optimization. \citet{wachter2018counterfactual} minimize a loss that
combines the squared distance between the model output and the target with the distance to the original instance,
and increase the weight of the first term until the class changes. The method returns one counterfactual and
requires a differentiable model, so it does not apply to tree ensembles. The contrastive explanation method of
\citet{dhurandhar2018cem} searches for a pertinent negative, the minimal set of features whose absence changes the
decision, and adds an autoencoder term that keeps the result close to the data. CFProto \cite{vanlooveren2021cfproto}
adds a term that pulls the candidate toward a prototype of the target class, which speeds up convergence and
improves plausibility, and it can work with numerical estimates when gradients are unavailable. The gradient variant
of DiCE optimizes a set of $k$ counterfactuals jointly and adds a determinantal point process term that rewards
dissimilarity among them \cite{mothilal2020dice}. \citet{laugel2023diversity} review the ways diversity has been
introduced in counterfactual generation, and several of the approaches they cover follow DiCE in defining diversity
as a distance between the returned counterfactuals and adding it to the objective. In all these cases the number of
alternatives is fixed in advance, and diversity, when present, is one more term of the loss.

Latent-space methods move the search away from the attribute space. C-CHVAE \cite{pawelczyk2020cchvae}, REVISE
\cite{joshi2019revise} and CRUDS \cite{downs2020cruds} train a variational autoencoder, search for the counterfactual
in its latent space and decode the result. Since the decoder is trained on the data, the counterfactual tends to stay
close to the data distribution, which addresses plausibility directly. The cost is a generative model that has to be
trained and a search that is harder to constrain, because a mutability constraint stated over the attributes does
not correspond to a simple restriction of the latent space. CLUE \cite{antoran2021clue} uses similar machinery for a
different goal, looking for changes that reduce the uncertainty of a Bayesian model rather than changes that flip the
class.

Model-specific methods exploit the structure of tree ensembles, to which gradient methods do not apply. Feature
Tweaking \cite{tolomei2017tweaking} enumerates the root-to-leaf paths that end in the desired class and computes the
smallest adjustment of the input that satisfies one of them. FOCUS \cite{lucic2022focus} replaces the hard splits
with sigmoid functions, so that gradient descent can run over a differentiable approximation of the ensemble. These
methods are exact or nearly exact for the models they target but do not transfer to other model families. We do not
consider them further, because the methods studied here access the model only through its predictions and are
compared on three model families.

Instance-based and graph-based methods build the counterfactual from points that already exist in the data or that
are sampled around the instance. NICE \cite{brughmans2024nice} starts from the nearest training instance of the
opposite class and copies its attribute values one at a time until the decision changes. Growing Spheres
\cite{laugel2018growing} samples points in spherical shells of increasing radius around the instance until one of
them falls in the desired class, and then reduces the number of changed attributes. FACE \cite{poyiadzi2020face}
builds a graph over the training data, weighted by density, and returns the shortest path to a point of the desired
class, so that the counterfactual is a real data point reached through dense regions and feasibility is part of the
construction. The method needs no gradients, although the implementation available in CARLA \cite{pawelczyk2021carla}
runs only on neural networks.

Constraint-based methods compute counterfactuals exactly under declared constraints. \citet{ustun2019recourse}
approach the problem from the side of recourse. For linear classifiers they find the action of minimum cost with
integer programming, subject to actionability constraints, and they approximate other models locally. MACE
\cite{karimi2020mace} encodes the model, the distance and the plausibility constraints as a satisfiability problem
and obtains counterfactuals with optimality guarantees from a solver. The implementation distributed in OmniXAI under
the same name retrieves candidates from the training data and refines them with numerically estimated gradients, and
should not be confused with the original method. These methods offer the strongest guarantees in the literature, and
they pay for them in what they require of the model. The guarantees hold only when the model can be written as a set
of linear or logical constraints. This is direct for a linear classifier. For tree ensembles and neural networks the
encoding, and with it the cost of the solver, grows with the size of the model, and for a model that can only be
queried for its predictions no such encoding exists. The QD algorithms in this work give no optimality guarantee but
treat the model as a black box.

Evolutionary and metaheuristic methods are the closest relatives of this work. They search with a population of
candidates and need only the predictions of the model. MOC \cite{dandl2020moc} runs a modified NSGA-II over four
objectives (validity, distance, number of changed attributes and plausibility) and returns a Pareto front of
non-dominated counterfactuals. It is the natural reference for any claim about diversity obtained by evolutionary
means, but its front separates solutions by their objective values and not by the change strategy they represent.
CERTIFAI \cite{sharma2020certifai} generates counterfactuals with a genetic algorithm and derives measures of
robustness and fairness from them, and GeCo \cite{schleich2021geco} combines a genetic search with plausibility
constraints and database techniques that make the search fast enough for interactive use. The genetic variant of
DiCE also belongs here, since its model-agnostic implementation evolves a population under the DiCE loss. It is
part of the DiCE library and not of the original paper, which presents the gradient method, and it is the search
whose selection step this work replaces. CFNOW
\cite{deoliveira2024cfnow} uses a two-phase tabu search that first finds a valid counterfactual and then refines it to
escape local optima. Like the genetic methods, it uses only the class probabilities returned by the model and no
information about its internals.

\citet{zhou2025roadmap} review this family in their roadmap on evolutionary computation and explainable AI. They argue
that evolutionary computation suits counterfactual generation because it treats the model as a black box and offers
mature tools for multi-objective search. They also note that counterfactual methods remain focused on single
instances and say little about the global behavior of the model, and that better measures of explanation quality are
still needed. Finally, they suggest QD algorithms as a way of showing a range of behaviors in counterfactual examples.
None of the methods reviewed above does this. Each returns either one counterfactual or a set whose diversity comes
from a penalty in the objective, as in DiCE, or from the trade-off between objectives, as in MOC, and none organizes
its output by change strategy.

QD algorithms return a set of solutions organized by behavior descriptors chosen by the user rather than by the
objective \cite{pugh2016qd}. The family includes novelty search \cite{lehman2011abandoning}, novelty search with local
competition \cite{lehman2011nslc}, MAP-Elites \cite{mouret2015mapelites} and surprise search
\cite{gravina2019surprise}. To our knowledge, none of them has been applied to counterfactual generation. In this work
each of the four replaces the selection step of the genetic search of DiCE, and Section 3 describes them together
with the behavior descriptor that connects them to the counterfactual problem.
