"""Two tests of whether a hidden signal is worth giving to a value estimate, run on recorded episodes
with no trained agent. Both follow Ebi et al., "Informed Asymmetric Actor-Critic" (arXiv 2509.26000),
sections 4.1 and 4.2; where this differs from the paper is said at each function.

Both are proxies: the paper itself reports signals that pass strongly and bring no gain in play. They
choose what to try first; a comparison in training decides.

Samples of one run are not independent, and neither are runs of two bots on one seed (the same map).
`groups` names what is independent (the seed): folds, permutations and resamples all move whole groups.

A number that is not finite gives no verdict. Both p-values are counts ("how many draws were not above
this"), and a comparison with what is not a number is false: left to itself, a statistic or a gain that
is not a number would count no draw at all and come out as the smallest p there is. So a test whose
inputs, statistic or draws hold such a number says its p is not a number, and `verdict` says
`no verdict`."""

import math

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

LEAF = 5  # smallest leaf of a tree: a little smoothing against samples that repeat within a run
ALPHA = 0.05
# When the visible summary predicts this share of a bundle or more, the bundle is called `seen` and
# neither test is read. What is left of such a bundle is mostly the forest's own error, which follows
# the visible values just as its error on the target does, so the residual test finds a relation that
# is not there; and the bundle, being the visible values in another form, helps the forest predict
# although it tells nothing new. A test shows both.
SEEN = 0.8
NO_VERDICT = "no verdict"


def _finite(*arrays):
    return all(np.isfinite(np.asarray(array, dtype=float)).all() for array in arrays)


def crossfit(features, values, groups, *, folds, trees, seed):
    """Predictions of `values` (n,) or (n, k) from `features`, each sample predicted by a forest that
    saw no sample of its group."""
    values = np.asarray(values, dtype=float)
    flat = values.ndim == 2 and values.shape[1] == 1
    fitted = values.ravel() if flat else values
    out = np.empty_like(fitted)
    for train, test in GroupKFold(n_splits=folds).split(features, groups=groups):
        forest = RandomForestRegressor(n_estimators=trees, min_samples_leaf=LEAF, random_state=seed, n_jobs=-1)
        forest.fit(features[train], fitted[train])
        out[test] = forest.predict(features[test])
    return out.reshape(values.shape)


def gram(rows):
    """Gaussian kernel matrix of `rows` (n, d), each column scaled to unit spread, the width set to the
    median distance between distinct points. A signal with no spread gives a constant matrix."""
    rows = np.asarray(rows, dtype=float)
    spread = rows.std(axis=0)
    rows = (rows - rows.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    squares = (rows * rows).sum(axis=1)
    distance = np.maximum(squares[:, None] + squares[None, :] - 2.0 * rows @ rows.T, 0.0)
    positive = distance[distance > 0]
    if positive.size == 0:
        return np.ones_like(distance, dtype=np.float32)
    return np.exp(-distance / np.median(positive)).astype(np.float32)


def hsic(first, second):
    """The unbiased estimate of the Hilbert-Schmidt independence criterion of two kernel matrices
    (Song et al. 2012): near zero when the two are independent, whatever the number of samples."""
    n = len(first)
    first, second = first.astype(float), second.astype(float)
    np.fill_diagonal(first, 0.0)
    np.fill_diagonal(second, 0.0)
    whole = (first * second).sum()
    totals = first.sum() * second.sum() / ((n - 1) * (n - 2))
    cross = 2.0 * (first.sum(axis=0) @ second.sum(axis=0)) / (n - 2)
    return (whole + totals - cross) / (n * (n - 3))


def _members(groups):
    members = {}
    for index, group in enumerate(groups):
        members.setdefault(group, []).append(index)
    return list(members.values())


def residual_test(visible, target, hidden, groups, *, folds, trees, permutations, seed):
    """Is `hidden` related to the part of `target` that `visible` does not explain?

    Both are regressed on `visible` (cross-fitted forests); the statistic is the HSIC of the two
    residuals; its null distribution comes from handing each group the hidden residuals of another
    group, sample by sample in order, which keeps each run's inner order and breaks only the pairing.
    -> {"statistic", "p", "samples", "predictable"}; p is one-sided, small when the two are related;
    `predictable` is the share of the bundle's spread that the visible summary predicts on unseen
    groups (mean over its columns that vary), the measure of how hidden the bundle is. Where an input,
    the statistic or the statistic of one permutation is not a finite number, p is not a number.

    Not as in the paper: runs here differ in length, so a pair of groups is cut to the shorter one
    (the estimate does not drift with the number of samples; a shorter null sample only widens it,
    which makes the test more cautious); and the kernel matrix is exact, not approximated."""
    target = np.asarray(target, dtype=float)
    hidden = np.asarray(hidden, dtype=float)
    if not _finite(visible, target, hidden):
        return {"statistic": math.nan, "p": math.nan, "samples": len(target), "predictable": math.nan}
    left = gram((target - crossfit(visible, target, groups, folds=folds, trees=trees, seed=seed))[:, None])
    rest = hidden - crossfit(visible, hidden, groups, folds=folds, trees=trees, seed=seed)
    spread = hidden.var(axis=0)
    varies = spread > 0
    predictable = float(np.mean(1.0 - (rest[:, varies] ** 2).mean(axis=0) / spread[varies])) if varies.any() else 1.0
    right = gram(rest)
    statistic = hsic(left, right)
    members = _members(groups)
    rng = np.random.default_rng(seed)
    drawn = np.empty(permutations)
    for draw in range(permutations):
        ours, theirs = [], []
        for own, other in zip(members, (members[i] for i in rng.permutation(len(members))), strict=True):
            length = min(len(own), len(other))
            ours += own[:length]
            theirs += other[:length]
        drawn[draw] = hsic(left[np.ix_(ours, ours)], right[np.ix_(theirs, theirs)])
    counted = _finite(statistic, drawn, predictable)
    return {
        "statistic": float(statistic),
        "p": (1 + int((drawn >= statistic).sum())) / (1 + permutations) if counted else math.nan,
        "samples": len(target),
        "predictable": predictable,
    }


def _one_sided(gains, resamples, rng):
    """Share of resamples (of whole groups) whose mean gain is not above zero. Not a number where a gain
    is not a finite number."""
    if not _finite(gains):
        return math.nan
    draws = rng.integers(0, len(gains), size=(resamples, len(gains)))
    return (1 + int((gains[draws].mean(axis=1) <= 0).sum())) / (1 + resamples)


def prediction_test(visible, target, hidden, groups, *, folds, trees, resamples, seed):
    """Does adding `hidden` to `visible` predict `target` better on runs the predictor has not seen?

    For each group, the gain is the mean squared error without the signal minus with it; p is the
    share of bootstrap resamples of groups whose mean gain is not above zero. The same is done for a
    control: the signal with its rows shuffled, which keeps its values and breaks their meaning. A
    control that passes says the gain is an artefact of the predictor, not of the signal.
    -> {"explained", "reduction", "p", "control_reduction", "control_p", "groups"}; `explained` is the
    share of the target's spread that the visible summary alone predicts, `reduction` the share of
    the remaining error that the signal removes. Where an input or a gain is not a finite number, the
    p it belongs to is not a number.

    Not as in the paper: the predictor is a forest on one decision's summary, where the paper trains
    a recurrent value estimate on the history."""
    target = np.asarray(target, dtype=float)
    hidden = np.asarray(hidden, dtype=float)
    rng = np.random.default_rng(seed)
    members = _members(groups)
    if not _finite(visible, target, hidden):
        nothing = dict.fromkeys(("explained", "reduction", "p", "control_reduction", "control_p"), math.nan)
        return nothing | {"groups": len(members)}

    def errors(features):
        return (target - crossfit(features, target, groups, folds=folds, trees=trees, seed=seed)) ** 2

    def gains(features):
        difference = without - errors(features)
        return np.array([difference[rows].mean() for rows in members])

    without = errors(visible)
    real = gains(np.hstack([visible, hidden]))
    control = gains(np.hstack([visible, hidden[rng.permutation(len(hidden))]]))
    base = np.array([without[rows].mean() for rows in members]).mean()
    spread = target.var()
    return {
        "explained": float(1.0 - without.mean() / spread) if spread > 0 else 0.0,
        "reduction": float(real.mean() / base) if base > 0 else 0.0,
        "p": _one_sided(real, resamples, rng),
        "control_reduction": float(control.mean() / base) if base > 0 else 0.0,
        "control_p": _one_sided(control, resamples, rng),
        "groups": len(members),
    }


def unread(residual, prediction):
    """The numbers a verdict reads that are not finite numbers, by name."""
    read = {
        "the share the visible summary predicts": residual["predictable"],
        "the residual test's p": residual["p"],
        "the prediction test's p": prediction["p"],
        "the control's p": prediction["control_p"],
    }
    return [name for name, value in read.items() if not math.isfinite(value)]


def verdict(residual, prediction):
    """One word for a bundle on a target, by the rule fixed before any record was read:
    `seen` when the visible summary already predicts the bundle (SEEN): it is then not hidden;
    `control` when the shuffled copy passes the prediction test too: the gain is then not believed;
    else `both`, `one` or `none` by how many of the two tests give p < ALPHA.

    Added after the first run (2026-12-01; no number of that run was other than finite): `no verdict`
    when a number read here is not a finite number (`unread` names them). Every comparison below is
    false for such a number, which read `one` for a prediction p of 0.01 beside two that were not numbers."""
    if unread(residual, prediction):
        return NO_VERDICT
    if residual["predictable"] >= SEEN:
        return "seen"
    if prediction["control_p"] < ALPHA:
        return "control"
    return ("none", "one", "both")[(residual["p"] < ALPHA) + (prediction["p"] < ALPHA)]
