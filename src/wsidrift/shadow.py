"""S9 (shadow disagreement, 0.3.0): could a model that agrees with yours on validated slides disagree on this batch?

After Detectron (Ginsberg, Liang & Krishnan, ICLR 2023), black-box and label-free. A shadow classifier is trained on the
baseline slides with the deployed model's own decisions as targets, and on the batch slides with the decisions
flipped; each batch slide weighs 1/(n_batch + 1) of a baseline slide, so the shadow can disagree on the batch only
where no validated slide holds it back. The statistic is the share of batch slides on which it disagrees.

The shadow is a k-nearest-neighbour vote in a fixed slide-feature space, a very flexible classifier.
Detectron uses a network as flexible as the deployed model; a linear shadow has no room to disagree. Under the weights
above a single baseline neighbour outweighs every batch neighbour, so at a batch slide the shadow:
* follows the majority decision of its baseline neighbours, if it has any. It disagrees when the model's decision
  differs from what similar validated slides received;
* otherwise follows its batch neighbours' flipped decisions. It disagrees when the slide sits among batch slides
  only, away from everything validated, unless those neighbours' decisions differ from its own.
Ties count as agreement. The test is an exact cluster permutation: whole clusters (the unit the batches were assembled
from) are reassigned between baseline and batch and the vote recomputed; the neighbour lists depend only on the
features, which must come from a fixed map (e.g. a projection fitted on external data).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clusters import _members, require_reachable
from .guards import binary, finite


def neighbours(x: np.ndarray, k: int) -> np.ndarray:
    """Indices of each row's k nearest other rows (Euclidean)."""
    x = np.asarray(x, float)
    sq = (x ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2 * x @ x.T
    np.fill_diagonal(d2, np.inf)
    k = min(k, len(x) - 1)
    return np.argsort(d2, axis=1, kind="stable")[:, :k]


def disagreement_rates(nbrs: np.ndarray, decisions: np.ndarray, in_batch: np.ndarray) -> np.ndarray:
    """Shadow disagreement on the batch for each row of ``in_batch`` (P × n, True = batch slide)."""
    d = (np.asarray(decisions, float) >= 0.5).astype(int)
    in_batch = np.atleast_2d(np.asarray(in_batch, bool))
    nb_batch = in_batch[:, nbrs]                                   # P × n × k
    dn = d[nbrs][None]
    n_base = (~nb_batch).sum(-1)
    base_pos = ((~nb_batch) & (dn == 1)).sum(-1)
    flip_pos = (nb_batch & (dn == 0)).sum(-1)
    k = nbrs.shape[1]
    vote_base = np.sign(2 * base_pos - n_base)                     # +1 positive, −1 negative, 0 tie
    vote_batch = np.sign(2 * flip_pos - k)
    vote = np.where(n_base > 0, vote_base, vote_batch)
    disagree = (vote != 0) & ((vote > 0).astype(int) != d[None]) & in_batch
    return disagree.sum(1) / in_batch.sum(1)


def _decisions(d) -> np.ndarray:
    return binary(d, "decisions (the deployed model's 0/1 calls)")


def _same_length(x, d, g, name) -> None:
    if not len(x) == len(d) == len(g):
        raise ValueError(f"{name}: one feature row, one decision and one cluster id per slide "
                         f"({len(x)}, {len(d)} and {len(g)} given)")


@dataclass
class ShadowResult:
    disagreement: float
    p_value: float
    flagged: bool


class ShadowDisagreement:
    """S9. ``fit`` on the baseline slides' features, decisions (0/1) and cluster ids; ``score`` a batch."""

    def __init__(self, k: int = 5, alpha: float = 0.05, n_permutations: int = 999, seed: int = 0):
        self.k, self.alpha, self.n_permutations, self.seed = k, alpha, n_permutations, seed

    def fit(self, features: np.ndarray, decisions: np.ndarray, groups: np.ndarray) -> "ShadowDisagreement":
        self._x0, self._d0, self._g0 = finite(features, "baseline features"), _decisions(decisions), np.asarray(groups)
        _same_length(self._x0, self._d0, self._g0, "baseline")
        return self

    def score(self, features: np.ndarray, decisions: np.ndarray, groups: np.ndarray) -> ShadowResult:
        x1, d1 = finite(features, "batch features"), _decisions(decisions)
        _same_length(x1, d1, np.asarray(groups), "batch")
        x = np.vstack([self._x0, x1])
        d = np.concatenate([self._d0, d1])
        groups = np.concatenate([np.char.add("r|", self._g0.astype(str)),
                                 np.char.add("d|", np.asarray(groups).astype(str))])
        members = _members(groups)
        n_ref = len(np.unique(self._g0.astype(str)))
        if n_ref < 2 or len(members) - n_ref < 2:
            raise ValueError("need at least 2 clusters in each batch")
        require_reachable(self.alpha, self.n_permutations, n_ref, len(members) - n_ref, "S9 (shadow disagreement)")
        masks = np.zeros((self.n_permutations + 1, len(d)), bool)
        masks[0, len(self._d0):] = True
        rng = np.random.default_rng(self.seed)
        for i in range(1, self.n_permutations + 1):
            order = rng.permutation(len(members))
            masks[i, np.concatenate([members[j] for j in order[n_ref:]])] = True
        rates = disagreement_rates(neighbours(x, self.k), d, masks)
        obs, null = float(rates[0]), rates[1:]
        p = float((1 + np.sum(null >= obs - 1e-12)) / (1 + self.n_permutations))
        return ShadowResult(obs, p, bool(p < self.alpha))
