"""Fit at every grain, see where skill saturates, and compare two arms cell by cell."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from . import interval as ncv_module
from ._checks import real, whole_number
from ._stats import norm_ppf, t_ppf, wilcoxon_p
from .interval import check_interval
from .learners import fit_learner
from .metrics import tss
from .registry import RESPONSES, get_learner, resolve_metric
from .representation import timesift_set
from .response import (Folds, Response, align_folds, as_response, fold_map,
                       scorable_cells)

__all__ = ["Ladder", "aligned_predictions", "concat_ladders", "grain_ladder", "implied_skill",
           "ladder_from_rows", "ladder_over", "learner_dict", "mean_se", "out_of_fold",
           "paired_contrast", "per_variable", "place", "score_arm", "score_predictions",
           "scored_cells", "table_columns", "tss_inflation", "variable_means"]


@dataclass
class Ladder:
    """One score per ``(grain, learner, variable, fold)`` cell, and what produced it."""

    grain: np.ndarray
    learner: np.ndarray
    variable: np.ndarray
    fold: np.ndarray
    score: np.ndarray
    scorable: np.ndarray
    predictions: dict
    cells: object
    folds: Folds
    metric: str
    scorer: object
    response: str
    fits: dict
    ncv: dict | None = None

    def arm(self, name: str):
        """A mask over the rows of one grain-and-learner arm, named ``grain|learner``."""
        grain, learner = _split_arm(self, name)
        return (self.grain == grain) & (self.learner == learner)

    def summary(self):
        """The across-variable mean of the per-variable score, one row per arm."""
        level = variable_means(*_defined(self))
        rows = []
        for w in _ordered(self.grain):
            for ln in _ordered(self.learner):
                per = level.get((w, ln))
                if per is None:
                    continue
                rows.append(dict(learner=ln, grain=w,
                                 score=float(np.mean(list(per.values()))), n_variable=len(per)))
        for ln in {r["learner"] for r in rows}:
            same = [r for r in rows if r["learner"] == ln]
            best = max(same, key=lambda r: r["score"])
            for r in same:
                r["best"] = r is best
        return rows

    def __repr__(self) -> str:  # pragma: no cover - display only
        lines = [f"<timesift ladder> {len(set(self.grain))} grains x "
                 f"{len(set(self.learner))} learners",
                 f"metric: {self.metric} on {int(self.scorable.sum())} scorable cells"]
        rows = self.summary()
        for ln in dict.fromkeys(r["learner"] for r in rows):
            same = [r for r in rows if r["learner"] == ln]
            hi = max(same, key=lambda r: r["score"])
            lo = min(same, key=lambda r: r["score"])
            lines.append(f"  {ln}: best at {hi['grain']} ({hi['score']:.3f}), "
                         f"lowest at {lo['grain']} ({lo['score']:.3f})")
        return "\n".join(lines)


def grain_ladder(x, y, learners, folds=None, response: str = "presence_absence", metric=None,
                  control=None, keep_fits: bool = False, interval: str = "variables",
                  repeats: int = 1, seed: int = 1, verbose: bool = True) -> Ladder:
    """Cross-validate every learner at every grain, on one fold map and one mask of cells.

    Every arm sees identical splits and is restricted to identical cells, so the arms' means share
    a denominator and any two of them can be compared with ``paired_contrast``.

    ``folds`` left at ``None`` builds one with the defaults of ``fold_map``. Where both languages
    must see the same splits, build it once and read it in the other with ``read_folds``.

    ``control`` is the ``train_control`` every neural learner of the ladder trains under; a learner
    carrying settings of its own overrides it on the ones it names.

    ``interval="nested_cv"`` refits every arm inside every outer training set of every repetition,
    which is what ``paired_contrast(interval="nested_cv")`` reads an interval for the difference in
    risk off. Two tables whose contrast is to be read take the same ``folds``, ``repeats`` and
    ``seed``.
    """
    check_interval(interval)
    grains = timesift_set(x)
    learners = learner_dict(learners)
    pairs = [(w, name) for w in grains for name in learners]
    return ladder_over(grains, y, learners, pairs, folds=folds, response=response, metric=metric,
                       control=control, keep_fits=keep_fits, interval=interval, repeats=repeats,
                       seed=seed, verbose=verbose)


def ladder_over(grains, y, learners: dict, pairs, folds=None, response: str = "presence_absence",
                metric=None, control=None, keep_fits: bool = False, interval: str = "variables",
                repeats: int = 1, seed: int = 1, verbose: bool = True) -> Ladder:
    """The ladder over an explicit list of ``(grain, learner)`` pairs.

    A ladder asks for the full cross of its grains and learners; a run asks for the pairs whose
    learner can read the representation, and the search inside every outer training set of a
    selection asks for whichever of the two its caller holds. All three go through this one fold
    loop and this one scoring rule.
    """
    units = grains.units
    spec = RESPONSES.get(response)
    y = spec["prepare"](as_response(y)).align(units)
    if folds is None:
        folds = fold_map(y)
    folds = Folds.coerce(folds, units).align(units)
    f = folds.fold
    cells = spec["cells"](y, folds)
    score, metric_name = resolve_metric(metric, spec["metric"])
    levels = np.unique(f)

    grain, learner, variable, fold, value, ok = [], [], [], [], [], []
    predictions, fits = {}, {}
    for w, name in pairs:
        m, ln = grains[w], learners[name]
        arm = f"{w}|{name}"
        if verbose:
            print(f"fitting {name} at the {w} grain")
        p, per_fold = out_of_fold(m, y, f, levels, ln, response, control, keep_fits,
                                  group=folds.group)
        for k, fit in per_fold.items():
            fits[f"{arm}|{k}"] = fit
        predictions[arm] = p
        scored = score_arm(w, name, y, p, f, levels, cells, score)
        for key, into in (("grain", grain), ("learner", learner), ("variable", variable),
                          ("fold", fold), ("score", value), ("scorable", ok)):
            into.extend(scored[key])

    # Nested cross-validation refits every arm inside every outer training set of every
    # repetition, and keeps the predictions paired_contrast reads the interval off.
    ncv = None
    if interval == "nested_cv":
        maps = ncv_module.ncv_maps(y, f, folds.group, repeats, seed)
        kept = {}
        for w, name in pairs:
            m, ln = grains[w], learners[name]
            arm = f"{w}|{name}"
            if verbose:
                print(f"nested cross-validation of {arm}: {len(maps)} repetition(s)")

            def fit_predict(train, test, tag, m=m, ln=ln):
                fit = fit_learner(ln, m.take_units(train), y.take_units(train),
                                  response=response, control=control,
                                  group=_group_of(folds.group, train))
                return aligned_predictions(fit, m, y, test)

            kept[arm] = ncv_module.keep_runs(
                ncv_module.ncv_collect(fit_predict, y, maps, predictions[arm]))
        ncv = ncv_module.record(y, maps, kept)

    return ladder_from_rows(dict(grain=grain, learner=learner, variable=variable, fold=fold,
                                 score=value, scorable=ok),
                            predictions=predictions, cells=cells,
                            folds=Folds(fold=f, units=units), metric=metric_name, scorer=score,
                            response=response, fits=fits, ncv=ncv)


def aligned_predictions(fit, m, y: Response, rows) -> np.ndarray:
    """One fit's predictions for the units given, in the response's own order of variables.

    Keyed rather than positional, for the reason ``place`` is: a learner returning its responses in
    another order would otherwise scramble which prediction belongs to which one.
    """
    out = np.full((len(rows), len(y.variables)), np.nan)
    if not len(rows):
        return out
    raw = fit.predict(m.take_units(rows))
    column = {v: j for j, v in enumerate(y.variables)}
    for b, v in enumerate(fit.variables):
        out[:, column[v]] = raw[:, b]
    return out


def out_of_fold(m, y: Response, f: np.ndarray, levels, learner, response: str, control=None,
                keep_fits: bool = False, group=None):
    """One candidate over every fold, into the out-of-fold matrix the layers above read.

    The one fold loop of the package: a run, a ladder and the inner search of a selection all fit
    on the training units of a fold and predict its held-out ones, so they do it here rather than
    each carrying a copy. Nothing here knows whether the learner covers the responses jointly or
    one at a time; it is handed the whole response matrix either way.
    """
    p = np.full(y.values.shape, np.nan)
    fits = {}
    for k in levels:
        train = np.flatnonzero(f != k)
        held = m.take_units(np.flatnonzero(f == k))
        fit = fit_learner(learner, m.take_units(train), y.take_units(train), response=response,
                          control=control, group=_group_of(group, train))
        place(p, y, held.units, fit.variables, fit.predict(held))
        if keep_fits:
            fits[int(k)] = fit
    return p, fits


def _group_of(group, rows):
    """The grouping of the rows a fit is handed, or ``None`` where the map carries none."""
    return None if group is None else tuple(group[i] for i in rows)


def place(p: np.ndarray, y: Response, units, variables, predicted: np.ndarray) -> np.ndarray:
    """Write a block of predictions into the out-of-fold matrix, keyed on both axes.

    Keyed rather than positional: a learner returning its responses in another order would
    otherwise scramble which prediction belongs to which one, silently.
    """
    row = {u: i for i, u in enumerate(y.units)}
    column = {v: j for j, v in enumerate(y.variables)}
    for a, u in enumerate(units):
        for b, v in enumerate(variables):
            p[row[u], column[v]] = predicted[a, b]
    return p


def score_arm(grain, learner, y: Response, p: np.ndarray, f: np.ndarray, levels,
              cells, score, at: dict | None = None) -> dict:
    """One arm's cells: which of them a score is defined on, and the score of each.

    A ladder and a selection both read a level off this, so the two report the same quantity
    computed the same way rather than each computing it. ``at``, where given, maps each
    ``(fold, variable)`` to one cut, handed to the metric as its third argument: the cell is then
    read at a cut learned elsewhere rather than one chosen on it.
    """
    rows = dict(grain=[], learner=[], variable=[], fold=[], score=[], scorable=[])
    unsettled = []
    for k in levels:
        take = f == k
        for j, v in enumerate(y.variables):
            ok = cells.is_scorable(v, int(k))
            if ok and not np.isfinite(p[take, j]).all():
                unsettled.append((v, int(k)))
            rows["grain"].append(grain)
            rows["learner"].append(learner)
            rows["variable"].append(v)
            rows["fold"].append(int(k))
            rows["scorable"].append(ok)
            if not ok:
                rows["score"].append(np.nan)
            elif at is None:
                rows["score"].append(score(y.values[take, j], p[take, j]))
            else:
                rows["score"].append(score(y.values[take, j], p[take, j], at[(int(k), v)]))
    _check_finite(unsettled, grain, learner)
    return rows


def _check_finite(unsettled, grain, learner) -> None:
    """A scorable cell is one every candidate has to carry a prediction for.

    A threshold metric returns NaN on a cell holding a prediction that is not a number, which is
    the same NaN a cell with no score in it returns, so a network whose training diverged would be
    reported as an unscorable cell and dropped from the combiner without a word. It is a fit that
    did not settle, and it stops the run where it happened.
    """
    if not unsettled:
        return
    arm = "the predictions hold" if grain is None and learner is None         else f"the {grain}|{learner} arm holds"
    plural = "s" if len(unsettled) > 1 else ""
    raise ValueError(f"{arm} no number on {len(unsettled)} scorable cell{plural}, first "
                     f"{unsettled[0][0]} in fold {unsettled[0][1]}. A scorable cell is one every "
                     "candidate carries, so this is a fit that did not settle rather than a cell "
                     "with no score in it.")


def _align_predictions(p, y: Response) -> np.ndarray:
    """Predictions in the rows and columns of the response they are scored against, joined by name
    where they carry names and read by position where they do not."""
    mapping = isinstance(p, Mapping)
    columns = p.keys() if mapping else getattr(p, "columns", None)
    named_rows = True
    if mapping or (columns is not None and all(isinstance(c, str) for c in columns)):
        named_rows = "id" in columns
        p = as_response({c: p[c] for c in columns})
    if not isinstance(p, Response):
        p = np.asarray(p, dtype=np.float64)
        if p.ndim == 1:
            p = p.reshape(-1, 1)
        if p.shape != y.values.shape:
            raise ValueError(f"`p` has the shape {p.shape} and the response {y.values.shape}. "
                             "Predictions without names are read in the order of the response, so "
                             "the two have one shape.")
        return p
    if not named_rows:
        if len(p.units) != len(y.units):
            raise ValueError(f"`p` holds {len(p.units)} rows and no `id` column, for a response of "
                             f"{len(y.units)} units.")
        p = replace(p, units=y.units)
    at = []
    for have, want, what, side in ((p.units, y.units, "unit", "row"),
                                   (p.variables, y.variables, "variable", "column")):
        position = {name: i for i, name in enumerate(have)}
        gone = [name for name in want if name not in position]
        if gone:
            raise ValueError(f"`p` holds no {side} for {len(gone)} {what}"
                             f"{'s' if len(gone) > 1 else ''} of the response, first: {gone[0]}. "
                             f"Predictions are matched to the response by {what} name.")
        at.append([position[name] for name in want])
    return p.values[np.ix_(*at)]


def score_predictions(y, p, folds, cells=None, metric: str = "roc_auc") -> dict:
    """Score held-out predictions on the cells the mask allows.

    The scoring every arm of a ladder and every candidate of a run goes through, reachable on its
    own for a prediction matrix that came from somewhere else: a combination of arms, a model
    fitted outside the package, predictions read back from a file. A cell is one response in one
    fold, and the mask is computed from the response and the fold map alone, never from a model,
    which is what keeps two arms comparable.

    ``p`` is matched to the response by name where it carries names: a ``Response``, a mapping or a
    data frame of one column per variable, whose ``id`` column, where it holds one, names the units.
    An array is read in the order of the response and has its shape, and so are the rows of a
    table without an ``id``.
    """
    y = as_response(y)
    f = align_folds(folds, y.units)
    if cells is None:
        cells = scorable_cells(y, f)
    rows = score_arm(None, None, y, _align_predictions(p, y), f, np.unique(f), cells,
                     resolve_metric(metric)[0])
    return {k: v for k, v in rows.items() if k not in ("grain", "learner")}


def ladder_from_rows(rows: dict, predictions: dict, cells, folds: Folds, metric: str,
                     fits: dict, scorer=None, response: str = "presence_absence",
                     ncv: dict | None = None) -> Ladder:
    scorer = resolve_metric(metric)[0] if scorer is None else scorer
    return Ladder(grain=np.asarray(rows["grain"]), learner=np.asarray(rows["learner"]),
                  variable=np.asarray(rows["variable"]), fold=np.asarray(rows["fold"]),
                  score=np.asarray(rows["score"], dtype=float),
                  scorable=np.asarray(rows["scorable"]), predictions=predictions, cells=cells,
                  folds=folds, metric=metric, scorer=scorer, response=response, fits=fits,
                  ncv=ncv)


def concat_ladders(a: Ladder, b: Ladder) -> Ladder:
    """Two arms' cells in one table, which is what a contrast between them reads."""
    if a.metric != b.metric:
        raise ValueError(f"one table is scored by {a.metric} and the other by {b.metric}")
    return Ladder(
        grain=np.concatenate([a.grain, b.grain]),
        learner=np.concatenate([a.learner, b.learner]),
        variable=np.concatenate([a.variable, b.variable]),
        fold=np.concatenate([a.fold, b.fold]),
        score=np.concatenate([a.score, b.score]),
        scorable=np.concatenate([a.scorable, b.scorable]),
        predictions={**a.predictions, **b.predictions}, cells=a.cells, folds=a.folds,
        metric=a.metric, scorer=a.scorer, response=a.response, fits={},
        ncv=ncv_module.join(a.ncv, b.ncv))


def variable_means(group, variable, value) -> dict:
    """Each group's mean within each variable, as ``{group: {variable: mean}}``.

    A variable is the independent replicate, so a cell mean is taken within a variable before
    anything is averaged across variables. Averaging cells directly would weight a variable by how
    many folds it happened to be scorable in. A ladder's arms, a selection's rows and a stack's
    candidates are all levelled off this, so the three report the same quantity computed the same
    way rather than each computing it.
    """
    acc: dict = {}
    for g, v, x in zip(group, variable, value):
        acc.setdefault(g, {}).setdefault(str(v), []).append(float(x))
    return {g: {v: float(np.mean(xs)) for v, xs in per.items()} for g, per in acc.items()}


def per_variable(ladder: Ladder) -> dict:
    """The mean score of each arm's variables over the folds it was scorable in."""
    level = variable_means(*_defined(ladder))
    return {(str(w), str(ln), str(v)): m
            for (w, ln), per in level.items() for v, m in per.items()}


def _defined(ladder: Ladder):
    """An arm-keyed view of the cells a score was defined on."""
    keep = ~np.isnan(ladder.score)
    return (list(zip(ladder.grain[keep], ladder.learner[keep])), ladder.variable[keep],
            ladder.score[keep])


def table_columns(table, names) -> dict:
    """A score table as arrays keyed by column, whether it arrived as a mapping or an object."""
    out = {}
    for name in names:
        holds = name in table if isinstance(table, dict) else hasattr(table, name)
        if not holds:
            raise KeyError(f'the table has no column called "{name}"')
        out[name] = np.asarray(table[name] if isinstance(table, dict) else getattr(table, name))
    return out


def scored_cells(scores):
    """The cells of a score table a level may be read from: scorable, and carrying a number.

    A fitted object's scores and a ladder's rows are the same table under two names, so the level
    of a candidate and the level of an arm are read off one rule.
    """
    table = table_columns(scores, ("candidate", "variable", "score", "scorable"))
    keep = table["scorable"].astype(bool) & np.isfinite(table["score"].astype(float))
    return table["candidate"][keep], table["variable"][keep], table["score"][keep]


def mean_se(values) -> tuple[float, float]:
    """A level and the spread of the variables it was averaged over, in one place, so a ladder and
    a selection report the same quantity computed the same way."""
    v = np.asarray([x for x in np.asarray(values, dtype=float) if not np.isnan(x)])
    if not len(v):
        return float("nan"), float("nan")
    se = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
    return float(v.mean()), se


def paired_contrast(ladder: Ladder, a: str, b: str, interval: str = "variables") -> dict:
    """The difference between two arms, taken inside each cell both scored.

    Two arms scored on the same held-out units do not necessarily have the same set of defined
    cells, so a difference of two marginal means is not a difference between the arms. Pairing
    removes the variation between variables and the part of a threshold-selected metric's bias
    that the design sets, but not the part that belongs to each arm: how far TSS read at its best
    cut is inflated depends on how an arm's predictions are distributed as well as on the presence
    counts, so two arms of equal skill on the same cell can carry different biases. A TSS contrast
    is best read beside the same contrast under ``roc_auc``, which has no cut to choose.

    Each arm is named whole, ``grain|learner``. A learner named alone would take its best grain,
    chosen on the scores the contrast is then read off, and pairing does not remove that choice;
    ``select_grain`` chooses a grain on inner folds instead and contrasts the selection through
    ``compare``. The interval is Student's t on one degree of freedom fewer than there are
    variables, and ``p_method`` says whether the signed-rank p-value is ``"exact"`` or the
    ``"normal"`` approximation, which it is when the per-variable differences hold a zero or a tie
    or number fifty or more.

    ``interval="nested_cv"`` replaces that interval with one for the difference in the two arms'
    risk on a new sample, by the nested cross-validation of Bates, Hastie and Tibshirani (2024)
    read on the difference of the two arms' cell scores, which needs a ladder fitted with
    ``grain_ladder(interval="nested_cv")``.
    """
    check_interval(interval)
    hit_a, hit_b = ladder.arm(a), ladder.arm(b)
    key = np.char.add(np.char.add(ladder.variable.astype(str), "|"), ladder.fold.astype(str))
    defined_a = hit_a & ~np.isnan(ladder.score)
    defined_b = hit_b & ~np.isnan(ladder.score)
    shared = np.intersect1d(key[defined_a], key[defined_b])
    if not len(shared):
        raise ValueError("the two arms share no cell both scored")

    ix_a = {k: i for i, k in zip(np.flatnonzero(defined_a), key[defined_a])}
    ix_b = {k: i for i, k in zip(np.flatnonzero(defined_b), key[defined_b])}
    diff = np.asarray([ladder.score[ix_a[k]] - ladder.score[ix_b[k]] for k in shared])
    variable = np.asarray([k.split("|")[0] for k in shared])

    by_variable = np.asarray([diff[variable == v].mean() for v in np.unique(variable)])
    n = len(by_variable)
    d, se = mean_se(by_variable)
    half = t_ppf(0.975, n - 1) * se if n > 1 else float("nan")
    centre, lower, upper = d, d - half, d + half
    if interval == "nested_cv":
        read = ncv_module.ncv_read(ladder.ncv, [_label(ladder, a), _label(ladder, b)],
                                   ladder.response, ladder.scorer)
        centre, lower, upper = read["center"], read["lower"], read["upper"]
    p, method = _wilcoxon(by_variable)
    return dict(a=_label(ladder, a), b=_label(ladder, b), diff=d, center=centre, lower=lower,
                upper=upper, n_variable=n, n_cell=len(shared),
                n_favour=int((by_variable > 0).sum()), p_value=p, p_method=method,
                interval=interval)


def tss_inflation(y: Response, folds, skill=(0.6, 0.7, 0.9), replicates: int = 200,
                  seed: int = 1) -> list[dict]:
    """How much a threshold chosen on the scored units inflates the level it reports.

    The true skill statistic (TSS) is overestimated when the threshold is chosen to maximise TSS
    on the same held-out observations used to report the score. The fewer presences there are in
    the held-out data, the more TSS tends to overestimate population skill. ``tss_inflation``
    estimates the TSS that a given sampling design would report for a known population skill.
    ``implied_skill`` reverses this calculation: given a reported TSS, it estimates the population
    skill that would yield that score on average under the same sampling design and assumed
    prediction distribution. This simulation-based matching follows the principle of indirect
    inference (`Gouriéroux et al., 1993
    <https://stat.cmu.edu/~cshalizi/462/readings/Indirect%20Inference%20%28Gourieroux%2C%20Monfort%20and%20Renault%29.pdf>`_).

    Predictions are simulated for each skill value as normal scores of equal variance, at the cell
    sizes and presence counts of this design, and the TSS is read at its best threshold the way a
    ladder reports a level. The mean reading minus the skill is the inflation. It is an expectation: a
    level is optimistic on average, not a bound every reading sits above. Predictions distributed
    otherwise inflate by a different amount at the same skill, which is also why a paired difference
    is not free of it.

    Each ``skill`` is 0 or more and below 1. A skill of 1 is two classes that never overlap, which
    no finite separation of normal scores plants.
    """
    skill = real(skill, "skill", least=0, below=1, several=True).tolist()
    replicates = whole_number(replicates, "replicates", 1)
    cells = scorable_cells(y, folds)
    keep = cells.scorable
    if not keep.any():
        raise ValueError("no cell of this design is scorable, so there is no level to measure")

    rng = np.random.default_rng(seed)
    out = []
    for target in skill:
        delta = 2 * norm_ppf((target + 1) / 2)
        per_replicate = np.empty(replicates)
        for r in range(replicates):
            by_variable = []
            for v in np.unique(cells.variable[keep]):
                rows = keep & (cells.variable == v)
                by_variable.append(np.mean([
                    tss(np.r_[np.ones(n_pos), np.zeros(n_neg)],
                        np.r_[rng.normal(delta, 1, n_pos), rng.normal(0, 1, n_neg)])
                    for n_pos, n_neg in zip(cells.pres_test[rows], cells.abs_test[rows])]))
            per_replicate[r] = float(np.mean(by_variable))
        out.append(dict(skill=target, reported=float(per_replicate.mean()),
                        inflation=float(per_replicate.mean()) - target,
                        lower=float(np.quantile(per_replicate, 0.025)),
                        upper=float(np.quantile(per_replicate, 0.975)),
                        replicates=replicates))
    return out


def implied_skill(y: Response, folds, observed, grid=None, replicates: int = 200,
                  seed: int = 1) -> list[dict]:
    """What population skill a level actually read is consistent with.

    ``tss_inflation`` maps a population skill to the level a design reports for it; this inverts
    that map, under the distribution of predictions ``tss_inflation`` plants; a model whose
    predictions are distributed otherwise is inflated by a different amount. It does not correct a
    difference between two arms, whose inflations need not be equal. ``grid`` is the skills the map
    is measured on before interpolating between them, at least two, each 0 or more and below 1.
    """
    grid = np.arange(0, 0.96, 0.05) if grid is None else \
        real(grid, "grid", least=0, below=1, several=True)
    if len(np.unique(grid)) < 2:
        raise ValueError("`grid` must hold at least two skills to interpolate between")
    forward = tss_inflation(y, folds, skill=grid, replicates=replicates, seed=seed)
    reported = np.asarray([r["reported"] for r in forward])
    skill = np.asarray([r["skill"] for r in forward])
    order = np.argsort(reported)
    reported, skill = reported[order], skill[order]
    observed = np.atleast_1d(np.asarray(observed, dtype=float))
    return [dict(observed=float(o), skill=float(np.interp(o, reported, skill)),
                 within_grid=bool(reported[0] <= o <= reported[-1])) for o in observed]


def learner_dict(learners):
    if isinstance(learners, dict):
        return {k: get_learner(v) for k, v in learners.items()}
    if not isinstance(learners, (list, tuple)):
        learners = [learners]
    out = {}
    for l in learners:
        l = get_learner(l)
        if l.name in out:
            raise ValueError(f'two learners are reported under the name "{l.name}". '
                             "Pass a dict to tell them apart.")
        out[l.name] = l
    return out


def _split_arm(ladder: Ladder, name: str):
    """The grain and the learner an arm names, matched whole against the labels the ladder
    carries rather than split at a ``|``, so a grain or a learner whose own name holds one is
    still found. A learner named alone is refused: its best grain would be chosen on the scores a
    contrast is then read off."""
    for grain, learner in zip(ladder.grain, ladder.learner):
        if f"{grain}|{learner}" == name:
            return str(grain), str(learner)
    whole = [f"{g}|{l}" for g, l in zip(ladder.grain, ladder.learner) if str(l) == name]
    if whole:
        raise KeyError(f'"{name}" names a learner and no grain. Its best grain would be chosen on '
                       f'the scores the contrast is read off, so name the arm whole, as '
                       f'"{whole[0]}", or let select_grain choose the grain on inner folds and '
                       f'contrast the selection through its `compare`')
    raise KeyError(f'no arm called "{name}" in this ladder')


def _best_arm(ladder: Ladder, name: str) -> str:
    """The arm a learner named alone is read at: its best grain on the ladder's own scores. That is
    the natural arm for describing a fitted model, and never the arm a contrast is computed on."""
    if any(f"{g}|{l}" == name for g, l in zip(ladder.grain, ladder.learner)):
        return name
    rows = [r for r in ladder.summary() if r["learner"] == name and r["score"] == r["score"]]
    return f'{max(rows, key=lambda r: r["score"])["grain"]}|{name}' if rows else name


def _label(ladder: Ladder, name: str) -> str:
    grain, learner = _split_arm(ladder, name)
    return f"{grain}|{learner}"


def _ordered(values):
    seen = []
    for v in values:
        if v not in seen:
            seen.append(v)
    return seen


def _wilcoxon(values) -> tuple[float, str | None]:
    if len(values) < 2 or not np.any(values != 0):
        return float("nan"), None
    return wilcoxon_p(values)
