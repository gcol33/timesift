from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from timesift._stats import norm_ppf, t_ppf, wilcoxon_p
from timesift.control import CONTROL_SETTINGS, as_control, train_control
from timesift.ladder import (grain_ladder, implied_skill, paired_contrast,
                             per_variable, score_predictions, tss_inflation, variable_means)
from timesift.learners import Learner, fit_learner
from timesift.metrics import (cohen_kappa, decision_threshold, kappa_score,
                              model_agreement, roc_auc, tss)
from timesift.representation import grain_matrix
from timesift.response import Response, fold_map, scorable_cells


def brute_tss(y, p):
    return max((np.sum((p >= c) & (y == 1)) / np.sum(y == 1)
                + np.sum((p < c) & (y == 0)) / np.sum(y == 0) - 1) for c in np.unique(p))


def sim(n_unit=48, days=120, noise=8.0, seed=1):
    rng = np.random.default_rng(seed)
    t = np.datetime64("2021-09-01T00:00:00", "s") + np.arange(24 * days) * np.timedelta64(1, "h")
    units = [f"p{i:03d}" for i in range(n_unit)]
    warmth = rng.normal(size=n_unit)
    value = np.concatenate([w * 1.5 + rng.normal(0, noise, len(t)) for w in warmth])
    readings = {"id": [u for u in units for _ in range(len(t))],
                "time": list(t) * n_unit, "value": list(value)}
    sign = np.resize([1, -1], 6)
    y = rng.binomial(1, 1 / (1 + np.exp(-3 * np.outer(warmth, sign))))
    return readings, Response(y.astype(float), tuple(units),
                              tuple(f"sp{j}" for j in range(6))), warmth


def test_tss_is_the_maximum_over_every_cut():
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = int(rng.integers(8, 60))
        y = rng.binomial(1, 0.35, n)
        if len(np.unique(y)) < 2:
            continue
        p = np.round(rng.random(n), 2)
        assert tss(y, p) == pytest.approx(brute_tss(y, p))


def test_the_score_does_not_depend_on_the_order_the_units_arrived_in():
    rng = np.random.default_rng(4)
    y = rng.binomial(1, 0.3, 50)
    p = np.round(rng.random(50), 2)
    o = rng.permutation(50)
    assert tss(y, p) == pytest.approx(tss(y[o], p[o]))
    assert roc_auc(y, p) == pytest.approx(roc_auc(y[o], p[o]))


def test_a_one_class_cell_has_no_skill_to_measure():
    assert np.isnan(tss([0, 0, 0], [0.1, 0.2, 0.3]))
    assert np.isnan(roc_auc([1, 1, 1], [0.1, 0.2, 0.3]))
    assert np.isnan(kappa_score([0, 0, 0], [0.1, 0.2, 0.3]))


def test_agreement_counts_the_decisions_two_models_make_differently():
    y = [1, 1, 0, 0]
    apart = model_agreement(y, [0.9, 0.8, 0.2, 0.1], [0.1, 0.2, 0.8, 0.9], "prevalence")
    assert apart["n_disagree"] == 4
    assert apart["a_right"] == 4
    assert apart["b_right"] == 0


def test_a_cell_needs_both_classes_on_both_sides_of_the_split():
    units = tuple(f"p{i:02d}" for i in range(10))
    folds = np.repeat(np.arange(1, 6), 2)
    y = np.zeros((10, 4))
    y[:, 0] = 1
    y[0, 2] = 1
    y[[0, 2, 4, 6], 3] = 1
    cells = scorable_cells(Response(y, units, ("all", "none", "one", "split")), folds)
    assert not cells.is_scorable("all", 1)
    assert not cells.is_scorable("none", 1)
    assert not cells.is_scorable("one", 1)
    assert cells.is_scorable("split", 1)
    assert not cells.is_scorable("split", 5)


def test_every_unit_lands_in_exactly_one_fold():
    _, y, _ = sim(n_unit=97)
    f = fold_map(y, v=10)
    assert len(f) == 97
    assert sorted(set(f)) == list(range(1, 11))
    counts = np.bincount(f)[1:]
    assert counts.max() - counts.min() <= 2


def test_a_signal_buried_in_hourly_noise_is_found_once_the_record_is_averaged():
    readings, y, _ = sim(n_unit=48, days=120, noise=20.0, seed=5)
    x = grain_matrix(readings, "id", "time", "value", grain=["day", "month"])
    lad = grain_ladder(x, y, "elasticnet", folds=fold_map(y, v=4, seed=3), verbose=False)
    rows = {r["grain"]: r["score"] for r in lad.summary()}
    assert rows["month"] > rows["day"]
    gain = paired_contrast(lad, "month|elasticnet", "day|elasticnet")
    assert gain["diff"] > 0


def test_a_learner_of_ones_own_needs_nothing_but_a_fit_and_a_predict():
    readings, y, _ = sim(n_unit=20, days=30)
    x = grain_matrix(readings, "id", "time", "value", grain="week")
    mine = Learner(name="mine",
                   fit=lambda x, y, **kw: y.mean(axis=0),
                   predict=lambda m, x: np.tile(m, (x.values.shape[0], 1)))
    p = fit_learner(mine, x, y).predict(x)
    assert p.shape == (20, 6)


def test_every_arm_is_scored_on_the_same_cells():
    readings, y, _ = sim(n_unit=36, days=60)
    x = grain_matrix(readings, "id", "time", "value", grain=["week", "month"])
    rank = Learner(name="rank",
                   fit=lambda x, y, **kw: y.mean(axis=0),
                   predict=lambda m, x: np.tile(m, (x.values.shape[0], 1)))
    lad = grain_ladder(x, y, {"a": rank, "b": rank}, folds=fold_map(y, v=3, seed=2),
                        verbose=False)
    marks = {arm: lad.scorable[(lad.grain == w) & (lad.learner == ln)].tolist()
             for arm, (w, ln) in {f"{w}|{ln}": (w, ln)
                                  for w in ("week", "month") for ln in ("a", "b")}.items()}
    assert len({tuple(v) for v in marks.values()}) == 1


def test_a_threshold_chosen_on_the_scored_units_inflates_the_level():
    rng = np.random.default_rng(41)
    units = tuple(f"p{i:03d}" for i in range(250))
    y = Response(rng.binomial(1, 0.15, (250, 6)).astype(float), units,
                 tuple(f"sp{j}" for j in range(6)))
    out = tss_inflation(y, fold_map(y, v=10, seed=3), skill=(0.6, 0.9), replicates=40, seed=8)
    assert all(r["inflation"] > 0 for r in out)
    assert out[0]["inflation"] > out[1]["inflation"]


def test_the_normal_quantile_and_the_signed_rank_p_value_are_the_ones_r_reports():
    # qnorm(0.975) and qnorm(0.005) to twelve places
    assert norm_ppf(0.975) == pytest.approx(1.959963984540, abs=1e-11)
    assert norm_ppf(0.005) == pytest.approx(-2.575829303549, abs=1e-11)
    # qt(0.975, df) and qt(0.995, df), printed by R to seventeen significant digits
    reference = {1: (12.706204736174694, 63.656741162871526), 2: (4.3026527297494619, 9.9248432009182892),
                 5: (2.5705818356363137, 4.0321429835552287), 9: (2.2621571627982049, 3.2498355415921254),
                 100: (1.9839715185235516, 2.6258905214380182), 1000: (1.9623390808264078, 2.5807546980659501)}
    for df, (q975, q995) in reference.items():
        assert t_ppf(0.975, df) == pytest.approx(q975, rel=1e-13)
        assert t_ppf(0.995, df) == pytest.approx(q995, rel=1e-13)
        assert t_ppf(0.025, df) == pytest.approx(-q975, rel=1e-13)
    # wilcox.test(1:10)$p.value and wilcox.test(c(-3,-1,2,4,5,6))$p.value, both exact
    assert wilcoxon_p(np.arange(1, 11)) == (pytest.approx(0.001953125, abs=1e-12), "exact")
    assert wilcoxon_p(np.array([-3.0, -1, 2, 4, 5, 6])) == (pytest.approx(0.21875, abs=1e-12),
                                                             "exact")
    # A zero takes the normal approximation, as wilcox.test(c(0, 1, 2, 3, 4), exact = FALSE) does
    assert wilcoxon_p(np.array([0.0, 1, 2, 3, 4])) == (pytest.approx(0.1003482464622909,
                                                                      abs=1e-7), "normal")


def test_the_contrast_interval_is_students_t_on_the_variables_and_the_p_value_names_its_method():
    from timesift import Ladder

    def ladder(a, b):
        score = np.asarray(a + b, dtype=float)
        return Ladder(grain=np.asarray(["week"] * 12), learner=np.asarray(["a"] * 6 + ["b"] * 6),
                      variable=np.asarray(["v1", "v1", "v2", "v2", "v3", "v3"] * 2),
                      fold=np.asarray([1, 2] * 6), score=score, scorable=np.ones(12, dtype=bool),
                      predictions={}, cells=None, folds=None, metric="tss", scorer=None,
                      response="presence_absence", fits={})

    got = paired_contrast(ladder([0.5, 0.625, 0.75, 0.875, 0.5, 0.625],
                                 [0.375, 0.5, 0.625, 0.625, 0.5, 0.5]), "week|a", "week|b")
    per = np.asarray([0.125, 0.1875, 0.0625])
    assert got["diff"] == pytest.approx(per.mean())
    assert got["upper"] - got["diff"] == pytest.approx(t_ppf(0.975, 2) * per.std(ddof=1) / np.sqrt(3))
    assert got["p_method"] == "exact"
    # A zero and a tie among the per-variable differences: the normal approximation, on purpose.
    tied = paired_contrast(ladder([0.75, 0.75, 0.875, 0.875, 0.5, 0.5],
                                  [0.625, 0.625, 0.75, 0.75, 0.5, 0.5]), "week|a", "week|b")
    assert tied["p_method"] == "normal"
    assert tied["p_value"] == pytest.approx(0.34577858615116019, abs=1e-7)


def test_a_level_is_the_mean_of_the_variable_means_wherever_it_is_read():
    """An arm's level, a candidate's level and a selection's level are one rule applied to three
    tables, so the rule is checked once and the three cannot drift apart."""
    readings, y, _ = sim(n_unit=36, days=60)
    x = grain_matrix(readings, "id", "time", "value", grain=["week", "month"])
    rank = Learner(name="rank",
                   fit=lambda x, y, **kw: y.mean(axis=0) + np.arange(y.shape[1]) / 100,
                   predict=lambda m, x: np.tile(m, (x.values.shape[0], 1)))
    lad = grain_ladder(x, y, rank, folds=fold_map(y, v=3, seed=2), verbose=False)

    flat = per_variable(lad)
    for row in lad.summary():
        mine = [v for (w, ln, _), v in flat.items()
                if w == row["grain"] and ln == row["learner"]]
        assert len(mine) == row["n_variable"]
        assert float(np.mean(mine)) == pytest.approx(row["score"])

    # And the primitive the three read is the mean within a variable before anything is averaged
    # across variables.
    level = variable_means(["a", "a", "a", "b"], ["v1", "v1", "v2", "v1"], [0.0, 1.0, 4.0, 2.0])
    assert level == {"a": {"v1": 0.5, "v2": 4.0}, "b": {"v1": 2.0}}


def test_inverting_the_map_recovers_the_skill_it_was_planted_from():
    from timesift.ladder import implied_skill
    rng = np.random.default_rng(61)
    units = tuple(f"p{i:03d}" for i in range(200))
    y = Response(rng.binomial(1, 0.2, (200, 6)).astype(float), units,
                 tuple(f"sp{j}" for j in range(6)))
    f = fold_map(y, v=5, seed=4)
    forward = tss_inflation(y, f, skill=(0.6,), replicates=60, seed=5)
    back = implied_skill(y, f, observed=forward[0]["reported"],
                         grid=np.arange(0.3, 0.95, 0.1), replicates=60, seed=5)
    assert back[0]["skill"] == pytest.approx(0.6, abs=0.05)
    assert back[0]["within_grid"]


def test_a_ladder_given_no_fold_map_builds_one():
    readings, y, _ = sim(n_unit=30, days=40, noise=1.0)
    x = grain_matrix(readings, "id", "time", "value", grain="week")
    lad = grain_ladder(x, y, [constant_learner()], verbose=False)
    # The same defaults `fold_map` would have been called with, so the two agree cell for cell.
    assert np.array_equal(lad.folds.fold, fold_map(y).fold)
    assert lad.folds.units == tuple(x.units)


def test_every_held_out_cell_is_the_prediction_for_that_unit_and_that_variable():
    readings, y, _ = sim(n_unit=30, days=40, noise=1.0)
    x = grain_matrix(readings, "id", "time", "value", grain="week")
    folds = fold_map(y, v=3, seed=4)
    lad = grain_ladder(x, y, [constant_learner()], folds=folds, verbose=False)
    p = lad.predictions["week|constant"]

    # The assembly is keyed by unit and by variable rather than by position, so every cell is
    # checkable against a refit on the same training units, matched by name on both axes.
    row = {u: i for i, u in enumerate(x.units)}
    column = {v: j for j, v in enumerate(y.variables)}
    for k in np.unique(folds.fold):
        train = np.flatnonzero(folds.fold != k)
        test = np.flatnonzero(folds.fold == k)
        fit = fit_learner(constant_learner(), x.take_units(train), y.take_units(train))
        held = x.take_units(test)
        expected = fit.predict(held)
        for a, unit in enumerate(held.units):
            for b, variable in enumerate(fit.variables):
                assert p[row[unit], column[variable]] == pytest.approx(expected[a, b])


def constant_learner():
    """A learner with nothing in it: every unit is predicted the mean of the fitting units."""
    return Learner(name="constant",
                   fit=lambda x, y, **_: dict(level=y.mean(axis=0)),
                   predict=lambda model, x: np.tile(model["level"], (x.values.shape[0], 1)))


def control_learner(seen, **own):
    """A learner that records the control it was trained under, so a test can read it back.

    Settings the learner carries are applied on top of the run's control by the fitter itself,
    which is what the encoders do, so both halves of the resolution are visible here.
    """
    def fit(x, y, *, control, **passed):
        seen.append(as_control(control).override(
            {k: v for k, v in passed.items() if k in CONTROL_SETTINGS}))
        return dict(level=y.mean(axis=0))

    return Learner(name="trained", fit=fit, params=dict(**own), multi="joint",
                   predict=lambda model, x: np.tile(model["level"], (x.values.shape[0], 1)))


def test_a_ladder_hands_its_control_to_every_learner_that_declares_one():
    readings, y, _ = sim(n_unit=30, days=40, noise=1.0)
    x = grain_matrix(readings, "id", "time", "value", grain=["week", "month"])
    seen = []
    grain_ladder(x, y, [control_learner(seen)], folds=fold_map(y, v=2, seed=4),
                 control=train_control(epochs=3), verbose=False)
    assert len(seen) == 2 * 2
    assert {c.epochs for c in seen} == {3}


def test_a_learner_carrying_a_setting_overrides_the_ladders_control_on_it():
    readings, y, _ = sim(n_unit=30, days=40, noise=1.0)
    x = grain_matrix(readings, "id", "time", "value", grain="week")
    seen = []
    grain_ladder(x, y, [control_learner(seen, epochs=11)], folds=fold_map(y, v=2, seed=4),
                 control=train_control(epochs=3, batch_size=8), verbose=False)
    assert {c.epochs for c in seen} == {11}
    assert {c.batch_size for c in seen} == {8}


def test_an_arm_that_holds_no_number_on_a_scorable_cell_stops_the_run():
    readings, y, _ = sim(n_unit=30, days=40, noise=1.0)
    x = grain_matrix(readings, "id", "time", "value", grain="week")

    def predict(model, x):
        p = np.tile(model["level"], (x.values.shape[0], 1))
        p[0, 0] = np.nan
        return p

    diverged = Learner(name="diverged", fit=lambda x, y, **_: dict(level=y.mean(axis=0)),
                       predict=predict)
    with pytest.raises(ValueError, match="did not settle"):
        grain_ladder(x, y, [diverged], folds=fold_map(y, v=2, seed=4), verbose=False)


def test_score_predictions_refuses_a_prediction_that_is_not_a_number():
    readings, y, _ = sim(n_unit=30, days=40, noise=1.0)
    folds = fold_map(y, v=2, seed=4)
    rng = np.random.default_rng(5)
    p = rng.random(y.values.shape)
    rows = score_predictions(y, p, folds)
    assert len(rows["score"]) == len(y.variables) * 2
    p[0, 0] = np.inf
    with pytest.raises(ValueError, match="the predictions hold no number"):
        score_predictions(y, p, folds)


def test_score_predictions_scores_one_row_per_variable_and_fold_on_the_masks_cells():
    readings, y, _ = sim(n_unit=36, days=40, noise=1.0)
    folds = fold_map(y, v=3, seed=2)
    rng = np.random.default_rng(6)
    rows = score_predictions(y, rng.random(y.values.shape), folds)
    assert set(rows) == {"variable", "fold", "score", "scorable"}
    assert len(rows["score"]) == len(y.variables) * 3
    assert set(rows["variable"]) == set(y.variables)
    for value, ok in zip(rows["score"], rows["scorable"]):
        assert np.isfinite(value) == bool(ok)


def test_score_predictions_reads_the_same_cells_and_numbers_a_ladder_arm_does():
    readings, y, _ = sim(n_unit=36, days=40, noise=1.0)
    x = grain_matrix(readings, "id", "time", "value", grain="week")
    folds = fold_map(y, v=3, seed=6)
    lad = grain_ladder(x, y, [constant_learner()], folds=folds, verbose=False)
    again = score_predictions(y, lad.predictions["week|constant"], folds)
    key = sorted(range(len(again["score"])),
                 key=lambda i: (str(again["variable"][i]), int(again["fold"][i])))
    order = sorted(range(len(lad.score)),
                   key=lambda i: (str(lad.variable[i]), int(lad.fold[i])))
    assert np.allclose([again["score"][i] for i in key], [lad.score[i] for i in order],
                       equal_nan=True)
    assert [bool(again["scorable"][i]) for i in key] == [bool(lad.scorable[i]) for i in order]


def test_score_predictions_takes_a_mask_and_a_metric_of_its_own():
    readings, y, _ = sim(n_unit=36, days=40, noise=1.0)
    folds = fold_map(y, v=3, seed=2)
    rng = np.random.default_rng(7)
    p = rng.random(y.values.shape)
    cells = scorable_cells(y, folds)
    blocked = replace(cells, scorable=np.zeros_like(cells.scorable))
    rows = score_predictions(y, p, folds, cells=blocked)
    assert not any(rows["scorable"])
    assert all(np.isnan(v) for v in rows["score"])
    assert not np.allclose(score_predictions(y, p, folds, metric="roc_auc")["score"],
                           score_predictions(y, p, folds, metric="tss")["score"],
                           equal_nan=True)
    with pytest.raises(KeyError, match="unknown metric"):
        score_predictions(y, p, folds, metric="nope")


def test_cohen_kappa_is_chance_corrected_and_symmetric():
    a = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    b = np.array([1, 1, 0, 0, 0, 1, 1, 0])
    assert cohen_kappa(a, a) == pytest.approx(1.0)
    assert cohen_kappa(a, b) == pytest.approx(cohen_kappa(b, a))
    assert 0 < cohen_kappa(a, b) < 1
    # Two labellings that agree exactly as often as chance alone would predict.
    assert cohen_kappa(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])) == pytest.approx(0.0)
    # One labelling that never varies leaves no chance-corrected agreement to read.
    assert np.isnan(cohen_kappa(np.ones(4), np.ones(4)))


def test_cohen_kappa_is_the_agreement_kappa_score_reads_against_the_response():
    rng = np.random.default_rng(8)
    y = rng.binomial(1, 0.4, 40)
    p = rng.random(40)
    thr = decision_threshold(y, p, "prevalence")
    assert kappa_score(y, p, "prevalence") == pytest.approx(cohen_kappa(y, (p >= thr).astype(int)))


def test_a_skill_no_separation_plants_is_refused_as_is_a_grid_with_nothing_to_interpolate():
    y = Response(values=np.tile([[0.0], [1.0]], (20, 1)),
                 units=tuple(f"p{i:02d}" for i in range(40)), variables=("sp1",))
    f = fold_map(y, v=2)
    for bad in ((0.6, 1), -0.2, float("nan"), ()):
        with pytest.raises(ValueError, match="`skill` must be finite numbers of 0 or more and below 1"):
            tss_inflation(y, f, skill=bad, replicates=5)
    with pytest.raises(ValueError, match="`replicates` is one whole number of 1 or more"):
        tss_inflation(y, f, replicates=0)
    with pytest.raises(ValueError, match="`grid` must be finite numbers"):
        implied_skill(y, f, observed=0.7, grid=(0.5, 1), replicates=5)
    with pytest.raises(ValueError, match="at least two skills"):
        implied_skill(y, f, observed=0.7, grid=0.5, replicates=5)
    assert [r["skill"] for r in tss_inflation(y, f, skill=0.6, replicates=5)] == [0.6]


def test_score_predictions_matches_predictions_that_carry_names_by_name():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(3)
    y = Response(values=rng.binomial(1, 0.4, (30, 4)).astype(float),
                 units=tuple(f"p{i:02d}" for i in range(1, 31)),
                 variables=("sp1", "sp2", "sp3", "sp4"))
    folds = fold_map(y, v=3, seed=2)
    p = rng.random((30, 4))
    want = score_predictions(y, p, folds)["score"]
    turned = Response(values=p[::-1, ::-1], units=y.units[::-1], variables=y.variables[::-1])
    table = {"id": list(turned.units),
             **{v: turned.values[:, j] for j, v in enumerate(turned.variables)}}
    by_column = pd.DataFrame(p[:, ::-1], columns=list(y.variables[::-1]))
    for given in (turned, table, pd.DataFrame(table), by_column, pd.DataFrame(p)):
        np.testing.assert_array_equal(score_predictions(y, given, folds)["score"], want)
    with pytest.raises(ValueError, match="no row for 1 unit of the response, first: p07"):
        score_predictions(y, turned.take_units([i for i in range(30) if i != 23]), folds)
    with pytest.raises(ValueError, match="no column for 1 variable of the response, first: sp2"):
        score_predictions(y, by_column.drop(columns="sp2"), folds)
    with pytest.raises(ValueError, match="holds 29 rows and no `id` column"):
        score_predictions(y, by_column.iloc[1:], folds)
    for wrong in (p[1:], p[:, 1:], p[:, 0]):
        with pytest.raises(ValueError, match="Predictions without names are read in the order"):
            score_predictions(y, wrong, folds)


def test_score_predictions_takes_one_vector_for_one_variable():
    y = Response(values=np.tile([[0.0], [1.0]], (10, 1)),
                 units=tuple(f"p{i:02d}" for i in range(20)), variables=("sp1",))
    folds = fold_map(y, v=2)
    p = np.random.default_rng(1).random(20)
    assert score_predictions(y, p, folds)["score"] == \
        score_predictions(y, p.reshape(-1, 1), folds)["score"]
