# metrics.py — agreement between annotation runs, as formulas. No database and no embedding
# model: plain values and numpy arrays in, numbers out, so every formula can be checked by hand.
#
# Three kinds of functions:
#   detection   nominal ratings of the same units by several raters (Cohen's kappa, Krippendorff's alpha)
#   content     two sets of labels for one comment, compared through a similarity matrix
#   bootstrap   confidence intervals by resampling the comments
#
# The functions that turn counts into a value accept arrays as well as single numbers
# (numpy broadcasting): the bootstrap calls them once for all resamples.

import numpy as np
from scipy.optimize import linear_sum_assignment

# Cosines of unit vectors are rounded by a few 1e-16, so two identical labels can reach
# 0.9999999999999999: without a tolerance tau = 1.0 would miss them.
HIT_TOLERANCE = 1e-9

# Rows of the resampling matrix kept in memory at once: repetitions x comments.
RESAMPLING_CHUNK = 2_000_000


def ratio(numerator, denominator):
    """numerator / denominator, nan where the denominator is 0 (undefined instead of an error)."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(denominator == 0, np.nan, numerator / denominator)


def plain(value):
    """A single number as Python float, an array as it is."""
    value = np.asarray(value, dtype=float)
    return float(value) if value.ndim == 0 else value


# --- Detection: nominal ratings -------------------------------------------------------------

def contingency_table(a, b, categories=None):
    """K x K table of two raters: cell [i, j] counts the units rated category i by a and j by b."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError(f'the two raters rated {len(a)} and {len(b)} units')
    if categories is None:
        categories = list(dict.fromkeys([*a, *b]))  # in order of first appearance
    position = {category: index for index, category in enumerate(categories)}
    table = np.zeros((len(categories), len(categories)))
    for value_a, value_b in zip(a, b):
        table[position[value_a], position[value_b]] += 1
    return table


def kappa_from_table(table):
    """Cohen's kappa from a contingency table (or many: shape (..., K, K)).

        kappa = (p_o - p_e) / (1 - p_e)
        p_o = share of units on the diagonal (both raters chose the same category)
        p_e = sum over categories k of p_a(k) * p_b(k): the agreement expected if both
              rated independently with their own shares of the categories

    1 = perfect agreement, 0 = as much as by chance, below 0 = less than by chance.
    nan if p_e = 1 (both raters used one and the same category throughout: nothing to measure).
    """
    table = np.asarray(table, dtype=float)
    total = table.sum(axis=(-2, -1))
    observed = ratio(np.trace(table, axis1=-2, axis2=-1), total)
    expected = ratio((table.sum(axis=-1) * table.sum(axis=-2)).sum(axis=-1), total ** 2)
    return plain(ratio(observed - expected, 1 - expected))


def cohen_kappa(a, b):
    """Cohen's kappa of two raters; a[i] and b[i] are their ratings of unit i (any nominal values)."""
    return kappa_from_table(contingency_table(a, b))


def coincidences(ratings, categories=None):
    """Per unit the K x K coincidence matrix of Krippendorff's alpha; shape (units, K, K).

    :param ratings: one row per unit with the values the raters gave it; None = not rated
    A unit rated by m raters contains m * (m - 1) ordered pairs of values from two different
    raters. Each pair (c, k) adds 1 / (m - 1) to cell [c, k], so the unit weighs m in total,
    as many as it has values. Units with fewer than two values cannot be compared: all zero.
    """
    ratings = [[value for value in row if value is not None] for row in ratings]
    if categories is None:
        categories = list(dict.fromkeys(value for row in ratings for value in row))
    position = {category: index for index, category in enumerate(categories)}
    result = np.zeros((len(ratings), len(categories), len(categories)))
    for unit, values in enumerate(ratings):
        if len(values) < 2:
            continue
        counts = np.zeros(len(categories))
        for value in values:
            counts[position[value]] += 1
        # pairs of two different raters: all pairs minus each value paired with itself
        result[unit] = (np.outer(counts, counts) - np.diag(counts)) / (len(values) - 1)
    return result


def alpha_from_coincidences(matrix):
    """Krippendorff's alpha for nominal data from a coincidence matrix (or many: shape (..., K, K)).

        alpha = 1 - D_o / D_e
        D_o = sum over c != k of o_ck / n                    observed disagreement
        D_e = sum over c != k of n_c * n_k / (n * (n - 1))   disagreement expected by chance
        o_ck = coincidences of the categories c and k, n_c = sum over k of o_ck, n = sum of all n_c

    Works for any number of raters and with missing ratings. 1 = perfect agreement,
    0 = as by chance. nan if only one category occurs (D_e = 0).
    """
    matrix = np.asarray(matrix, dtype=float)
    per_category = matrix.sum(axis=-1)
    total = per_category.sum(axis=-1)
    disagreeing = matrix.sum(axis=(-2, -1)) - np.trace(matrix, axis1=-2, axis2=-1)
    expected = ratio(total ** 2 - (per_category ** 2).sum(axis=-1), total - 1)
    return plain(1 - ratio(disagreeing, expected))


def krippendorff_alpha(ratings):
    """Krippendorff's alpha (nominal) of any number of raters.

    :param ratings: one row per unit, one value per rater; None where a rater did not rate the unit
    """
    return alpha_from_coincidences(coincidences(ratings).sum(axis=0))


# --- Content: two sets of labels ------------------------------------------------------------

def unique_labels(labels):
    """The labels of one comment as a set: repetitions removed, the first spelling kept.

    Two labels count as the same if they differ only in case or surrounding blanks, the rule
    the pipeline applies when it stores annotations (each criterion once per comment).
    """
    seen = {}
    for label in labels:
        seen.setdefault(label.strip().lower(), label.strip())
    return list(seen.values())


def cosine_similarity(vectors_a, vectors_b):
    """Matrix of the cosines between every row of a and every row of b; shape (len(a), len(b)).

        cos(a, b) = a . b / (|a| * |b|)

    One side without rows gives an empty matrix of the fitting shape.
    """
    a = np.asarray(vectors_a, dtype=float)
    b = np.asarray(vectors_b, dtype=float)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def best_matching(similarity):
    """Optimal 1:1 matching of the rows (labels of A) with the columns (labels of B).

    Every label is used at most once; among all such matchings of min(|A|, |B|) pairs the one
    with the highest sum of similarities is chosen (assignment problem, solved exactly by
    scipy's linear_sum_assignment, the "Hungarian algorithm"). The matching does not depend
    on tau: the threshold is applied afterwards, see count_hits.
    :return: (rows, columns, similarities) of the pairs, in the order of the rows
    """
    similarity = np.asarray(similarity, dtype=float)
    if similarity.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([])
    rows, columns = linear_sum_assignment(similarity, maximize=True)
    return rows, columns, similarity[rows, columns]


def count_hits(matched_similarities, tau):
    """m: how many matched pairs are similar enough to count as the same criterion (similarity >= tau)."""
    return int((np.asarray(matched_similarities, dtype=float) >= tau - HIT_TOLERANCE).sum())


def set_metrics(hits, size_a, size_b):
    """Overlap of two label sets A and B with m hits (the "soft intersection").

        precision = m / |A|     share of A's labels that B has as well
        recall    = m / |B|     share of B's labels that A has as well
        f1        = 2 * m / (|A| + |B|)        harmonic mean of precision and recall
        jaccard   = m / (|A| + |B| - m)        hits / size of the soft union

    With B as the reference (human), precision and recall have their usual meaning; between
    two equal runs only f1 and jaccard are symmetric. Undefined values are nan: precision if
    A is empty, recall if B is empty, f1 and jaccard only if both are empty. One empty side
    gives f1 = jaccard = 0.
    """
    hits = np.asarray(hits, dtype=float)
    size_a = np.asarray(size_a, dtype=float)
    size_b = np.asarray(size_b, dtype=float)
    return {
        'precision': plain(ratio(hits, size_a)),
        'recall': plain(ratio(hits, size_b)),
        'f1': plain(ratio(2 * hits, size_a + size_b)),
        'jaccard': plain(ratio(hits, size_a + size_b - hits)),
    }


def harmonic_mean(precision, recall):
    """2 * P * R / (P + R); 0 if both are 0, nan if one of them is undefined."""
    precision = np.asarray(precision, dtype=float)
    recall = np.asarray(recall, dtype=float)
    total = precision + recall
    with np.errstate(divide='ignore', invalid='ignore'):
        return plain(np.where(total == 0, 0.0, 2 * precision * recall / total))


def soft_metrics(similarity):
    """Overlap of two label sets without a threshold, in the style of BERTScore.

        soft_precision = mean over a in A of max over b in B of cos(a, b)
        soft_recall    = mean over b in B of max over a in A of cos(a, b)
        soft_f1        = harmonic mean of the two

    Every label is compared with its most similar counterpart; one label may serve several
    (no 1:1 matching). Empty sides as in set_metrics: a side without labels has no
    precision/recall of its own (nan), its counterpart gets 0, soft_f1 is 0; both empty: all nan.
    :param similarity: matrix of shape (|A|, |B|)
    """
    similarity = np.asarray(similarity, dtype=float)
    size_a, size_b = similarity.shape
    if size_a == 0 and size_b == 0:
        return {'soft_precision': np.nan, 'soft_recall': np.nan, 'soft_f1': np.nan}
    if size_a == 0:
        return {'soft_precision': np.nan, 'soft_recall': 0.0, 'soft_f1': 0.0}
    if size_b == 0:
        return {'soft_precision': 0.0, 'soft_recall': np.nan, 'soft_f1': 0.0}
    precision = float(similarity.max(axis=1).mean())
    recall = float(similarity.max(axis=0).mean())
    return {'soft_precision': precision, 'soft_recall': recall, 'soft_f1': harmonic_mean(precision, recall)}


def mean_defined(values):
    """Mean of the values that are defined (not nan); nan if none is. The "macro" average."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) else np.nan


# --- Bootstrap ------------------------------------------------------------------------------

def bootstrap_sums(per_unit, repetitions, seed):
    """Column sums of `per_unit` for `repetitions` resamples of its rows; shape (repetitions, columns).

    One resample draws as many units as there are, with replacement: some units come
    several times, others not at all. Instead of copying rows, each resample is a vector
    of counts (how often was unit i drawn?), and its column sums are counts @ per_unit.
    :param per_unit: array (units, columns) without nan
    :param seed: the same seed gives the same resamples
    """
    per_unit = np.asarray(per_unit, dtype=float)
    units = len(per_unit)
    generator = np.random.default_rng(seed)
    chunk = max(1, RESAMPLING_CHUNK // max(units, 1))
    sums = []
    for start in range(0, repetitions, chunk):
        size = min(chunk, repetitions - start)
        counts = generator.multinomial(units, np.full(units, 1 / units), size=size)
        sums.append(counts @ per_unit)
    return np.vstack(sums) if sums else np.empty((0, per_unit.shape[1]))


def percentile_interval(values, level):
    """Percentile bootstrap interval: the middle `level` (e.g. 0.95) of the resampled values.

    For 0.95 these are the 2.5th and the 97.5th percentile. Resamples in which the
    statistic is undefined (nan) are left out; (nan, nan) if none is defined.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)
