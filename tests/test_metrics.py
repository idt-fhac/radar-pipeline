import math

import numpy as np
import pytest

from radar.analysis import metrics

nan = math.nan


def approx(expected):
    """pytest.approx that also accepts nan as an expected value."""
    if isinstance(expected, dict):
        return {key: approx(value) for key, value in expected.items()}
    return pytest.approx(expected, nan_ok=True)


# --- Cohen's kappa ---------------------------------------------------------------------------

def test_kappa_of_a_table_worked_by_hand():
    #            b yes  b no
    #   a yes      20     5     p_o = (20 + 15) / 50 = 0.7
    #   a no       10    15     p_e = 25/50 * 30/50 + 25/50 * 20/50 = 0.5
    a = [True] * 25 + [False] * 25
    b = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    assert metrics.contingency_table(a, b).tolist() == [[20, 5], [10, 15]]
    assert metrics.cohen_kappa(a, b) == pytest.approx(0.4)
    assert metrics.cohen_kappa(b, a) == pytest.approx(0.4)  # symmetric


@pytest.mark.parametrize('a, b, kappa', [
    ([1, 0, 1, 0], [1, 0, 1, 0], 1.0),    # perfect agreement
    ([1, 1, 0, 0], [1, 0, 1, 0], 0.0),    # as much agreement as chance gives
    ([1, 0], [0, 1], -1.0),               # they always disagree
    (['a', 'b', 'c', 'a'], ['a', 'b', 'c', 'a'], 1.0),  # any nominal values, more than two categories
    ([1, 1, 1], [1, 1, 1], nan),          # one category only: chance agreement is 1, kappa undefined
    ([1, 1, 1], [0, 0, 0], 0.0),
])
def test_kappa_special_cases(a, b, kappa):
    assert metrics.cohen_kappa(a, b) == approx(kappa)


def test_kappa_needs_the_same_units():
    with pytest.raises(ValueError, match='units'):
        metrics.cohen_kappa([1, 0], [1])


def test_kappa_from_many_tables_at_once():
    tables = np.array([[[20, 5], [10, 15]], [[5, 0], [0, 5]]])
    assert metrics.kappa_from_table(tables) == pytest.approx([0.4, 1.0])


# --- Krippendorff's alpha --------------------------------------------------------------------

def test_alpha_of_krippendorffs_binary_example():
    # Krippendorff (2011), Computing Krippendorff's Alpha-Reliability, section B:
    # two observers, ten units; alpha = 1 - (20 - 1) * 4 / (14 * 6) = 0.095
    meg = [0, 1, 0, 0, 0, 0, 0, 0, 1, 0]
    owen = [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]
    ratings = list(zip(meg, owen))
    assert metrics.coincidences(ratings, categories=[0, 1]).sum(axis=0).tolist() == [[10, 4], [4, 2]]
    assert metrics.krippendorff_alpha(ratings) == pytest.approx(1 - 19 * 4 / (14 * 6))
    assert metrics.krippendorff_alpha(ratings) == pytest.approx(0.095, abs=0.0005)


def test_alpha_of_krippendorffs_example_with_four_observers_and_missing_values():
    # the same paper, section C: four observers, twelve units, five categories, nominal alpha = 0.743
    _ = None
    observers = [[1, 2, 3, 3, 2, 1, 4, 1, 2, _, _, _],
                 [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, _, 3],
                 [_, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, _],
                 [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, _]]
    ratings = list(zip(*observers))  # one row per unit
    assert metrics.krippendorff_alpha(ratings) == pytest.approx(0.743, abs=0.0005)
    # the last unit has a single value: it cannot be compared and changes nothing
    assert metrics.krippendorff_alpha(ratings[:-1]) == pytest.approx(metrics.krippendorff_alpha(ratings))
    assert metrics.coincidences(ratings)[-1].sum() == 0


@pytest.mark.parametrize('ratings, alpha', [
    ([(1, 1, 1), (0, 0, 0), (1, 1, 1)], 1.0),
    ([(1, 1), (1, 1)], nan),          # only one category occurs
    ([(1, None), (None, 0)], nan),    # no unit with two values
])
def test_alpha_special_cases(ratings, alpha):
    assert metrics.krippendorff_alpha(ratings) == approx(alpha)


def test_a_unit_weighs_as_many_as_it_has_values():
    # three raters, values a a b: 6 ordered pairs, each worth 1 / (3 - 1)
    matrix = metrics.coincidences([('a', 'a', 'b')], categories=['a', 'b'])[0]
    assert matrix.tolist() == [[1, 1], [1, 0]]
    assert matrix.sum() == 3


# --- Label sets ------------------------------------------------------------------------------

def test_unique_labels_ignores_case_and_blanks_and_keeps_the_first_spelling():
    assert metrics.unique_labels(['Preis', ' preis', 'Reichweite', 'PREIS ', 'Reichweite']) == ['Preis', 'Reichweite']
    assert metrics.unique_labels([]) == []


def test_cosine_similarity_does_not_depend_on_the_length_of_the_vectors():
    similarity = metrics.cosine_similarity([[1, 0], [0, 2], [3, 3]], [[5, 0], [1, 1]])
    assert similarity == pytest.approx(np.array([[1, 0.5 ** 0.5], [0, 0.5 ** 0.5], [0.5 ** 0.5, 1]]))


def test_cosine_similarity_of_an_empty_side_is_an_empty_matrix():
    assert metrics.cosine_similarity(np.zeros((0, 3)), [[1, 0, 0]]).shape == (0, 1)
    assert metrics.cosine_similarity([[1, 0, 0], [0, 1, 0]], np.zeros((0, 3))).shape == (2, 0)


def test_matching_is_one_to_one_and_optimal():
    # taking the best pair first (0.9) would leave 0.1 for the other label: sum 1.0 instead of 1.6
    rows, columns, similarities = metrics.best_matching([[0.9, 0.8], [0.8, 0.1]])
    assert list(zip(rows, columns)) == [(0, 1), (1, 0)]
    assert similarities == pytest.approx([0.8, 0.8])


def test_matching_of_sets_of_different_size_leaves_labels_over():
    rows, columns, similarities = metrics.best_matching([[0.2, 0.9], [0.95, 0.9], [0.3, 0.1]])
    assert list(zip(rows, columns)) == [(0, 1), (1, 0)]  # the third label of A stays unmatched
    assert similarities == pytest.approx([0.9, 0.95])


def test_one_label_cannot_match_two():
    # 'Preis' and 'Kosten' on one side, only 'Preis' on the other: one pair, not two
    rows, columns, similarities = metrics.best_matching([[1.0], [0.9]])
    assert len(similarities) == 1 and metrics.count_hits(similarities, 0.8) == 1


def test_matching_without_labels_on_one_side_is_empty():
    for shape in [(0, 0), (0, 3), (2, 0)]:
        assert [len(part) for part in metrics.best_matching(np.zeros(shape))] == [0, 0, 0]


def test_the_matching_maximises_similarity_and_the_threshold_comes_afterwards():
    # the matching with the highest sum is (0.99, 0.70) = 1.69; the other one, (0.81, 0.81) = 1.62,
    # would have two pairs above tau = 0.8. Defined behaviour: the matching does not know tau.
    rows, columns, similarities = metrics.best_matching([[0.99, 0.81], [0.81, 0.70]])
    assert similarities == pytest.approx([0.99, 0.70])
    assert metrics.count_hits(similarities, 0.8) == 1


@pytest.mark.parametrize('tau, hits', [(0.5, 3), (0.8, 2), (0.81, 1), (0.95, 1), (1.0, 0)])
def test_count_hits_includes_the_threshold(tau, hits):
    assert metrics.count_hits([0.8, 0.6, 0.95], tau) == hits


def test_the_same_label_is_a_hit_at_tau_one_despite_rounding():
    vector = np.array([[0.1, 0.7, 0.3]])
    similarity = metrics.cosine_similarity(vector, vector * 3)
    assert metrics.count_hits(similarity.ravel(), 1.0) == 1
    assert metrics.count_hits([1 - 1e-6], 1.0) == 0


def test_set_metrics_of_the_example_in_the_notes():
    # LLM {12, 40}, human {12, 33}: one hit
    assert metrics.set_metrics(1, 2, 2) == approx({'precision': 1 / 2, 'recall': 1 / 2, 'f1': 1 / 2, 'jaccard': 1 / 3})


@pytest.mark.parametrize('hits, size_a, size_b, expected', [
    (2, 2, 2, {'precision': 1, 'recall': 1, 'f1': 1, 'jaccard': 1}),
    (1, 1, 3, {'precision': 1, 'recall': 1 / 3, 'f1': 1 / 2, 'jaccard': 1 / 3}),
    (0, 2, 3, {'precision': 0, 'recall': 0, 'f1': 0, 'jaccard': 0}),
    (0, 2, 0, {'precision': 0, 'recall': nan, 'f1': 0, 'jaccard': 0}),   # B empty: nothing to recall
    (0, 0, 3, {'precision': nan, 'recall': 0, 'f1': 0, 'jaccard': 0}),   # A empty: nothing to be precise about
    (0, 0, 0, {'precision': nan, 'recall': nan, 'f1': nan, 'jaccard': nan}),  # both empty: not a case of level 2
])
def test_set_metrics_with_empty_sides(hits, size_a, size_b, expected):
    assert metrics.set_metrics(hits, size_a, size_b) == approx(expected)


def test_f1_is_the_harmonic_mean_of_precision_and_recall():
    values = metrics.set_metrics(2, 3, 5)
    assert values['f1'] == pytest.approx(metrics.harmonic_mean(values['precision'], values['recall']))
    assert metrics.harmonic_mean(0, 0) == 0
    assert math.isnan(metrics.harmonic_mean(nan, 0.5))


def test_set_metrics_for_many_comments_at_once():
    values = metrics.set_metrics([1, 0, 0], [2, 0, 0], [2, 3, 0])
    assert values['f1'] == approx(np.array([0.5, 0, nan]))
    assert values['precision'] == approx(np.array([0.5, nan, nan]))


def test_soft_metrics_take_the_best_counterpart_of_every_label():
    #        b1   b2   b3
    #  a1   0.9  0.2  0.5    best of a1: 0.9; best of b1, b2, b3: 0.9, 0.2, 0.5
    values = metrics.soft_metrics([[0.9, 0.2, 0.5]])
    assert values['soft_precision'] == pytest.approx(0.9)
    assert values['soft_recall'] == pytest.approx((0.9 + 0.2 + 0.5) / 3)
    assert values['soft_f1'] == pytest.approx(2 * 0.9 * (1.6 / 3) / (0.9 + 1.6 / 3))


def test_soft_metrics_let_one_label_serve_several():
    # both labels of A are close to the single label of B: no 1:1 restriction here
    values = metrics.soft_metrics([[0.9], [0.8]])
    assert values == approx({'soft_precision': 0.85, 'soft_recall': 0.9, 'soft_f1': 2 * 0.85 * 0.9 / 1.75})


@pytest.mark.parametrize('shape, expected', [
    ((0, 0), {'soft_precision': nan, 'soft_recall': nan, 'soft_f1': nan}),
    ((0, 2), {'soft_precision': nan, 'soft_recall': 0, 'soft_f1': 0}),
    ((2, 0), {'soft_precision': 0, 'soft_recall': nan, 'soft_f1': 0}),
])
def test_soft_metrics_with_empty_sides_follow_set_metrics(shape, expected):
    assert metrics.soft_metrics(np.zeros(shape)) == approx(expected)


def test_mean_defined_skips_undefined_values():
    assert metrics.mean_defined([0.5, nan, 1.0]) == pytest.approx(0.75)
    assert math.isnan(metrics.mean_defined([nan, nan]))
    assert math.isnan(metrics.mean_defined([]))


# --- Bootstrap -------------------------------------------------------------------------------

def test_a_resample_draws_as_many_units_as_there_are():
    # with the identity matrix the column sums are the counts themselves: how often each unit was drawn
    counts = metrics.bootstrap_sums(np.eye(7), repetitions=200, seed=1)
    assert counts.shape == (200, 7)
    assert (counts.sum(axis=1) == 7).all()
    assert (counts >= 0).all() and (counts == counts.round()).all()
    assert (counts == 0).any() and (counts > 1).any()  # with replacement: some missing, some repeated


def test_the_seed_fixes_the_resamples():
    values = np.arange(20.0).reshape(10, 2)
    first = metrics.bootstrap_sums(values, 50, seed=42)
    assert (metrics.bootstrap_sums(values, 50, seed=42) == first).all()
    assert (metrics.bootstrap_sums(values, 50, seed=43) != first).any()


def test_resampling_in_chunks_keeps_the_number_of_repetitions(monkeypatch):
    monkeypatch.setattr(metrics, 'RESAMPLING_CHUNK', 30)  # 10 units: three repetitions at a time
    assert metrics.bootstrap_sums(np.ones((10, 1)), 10, seed=1).tolist() == [[10.0]] * 10
    assert metrics.bootstrap_sums(np.ones((10, 1)), 0, seed=1).shape == (0, 1)


def test_resampled_means_scatter_around_the_mean_of_the_sample():
    values = np.random.default_rng(0).normal(5, 2, size=(400, 1))
    means = metrics.bootstrap_sums(values, 2000, seed=7)[:, 0] / 400
    assert means.mean() == pytest.approx(values.mean(), abs=0.01)
    assert means.std() == pytest.approx(values.std() / 400 ** 0.5, rel=0.1)  # the standard error of a mean


def test_percentile_interval_cuts_off_both_tails():
    low, high = metrics.percentile_interval(np.arange(1, 101), 0.9)
    assert (low, high) == pytest.approx((5.95, 95.05))
    assert metrics.percentile_interval([0.2, nan, 0.4], 0.5) == pytest.approx((0.25, 0.35))
    assert all(math.isnan(bound) for bound in metrics.percentile_interval([nan, nan], 0.95))
