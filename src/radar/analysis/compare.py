# compare.py — compares annotation runs with each other: LLM with LLM, LLM with human, human
# with human. Reads only: nothing is stored, every call computes the result afresh from
# annotation, criterion_mention and the embedding cache. The formulas are in metrics.py.
#
# Level 1, detection: does a comment have at least one criterion? Cohen's kappa per pair of
#     runs, Krippendorff's alpha for several runs.
# Level 2, content: the label sets of the two runs per comment, compared through the
#     embeddings of the labels. Only comments where at least one of the two has criteria.
# Level 3: all pairs of the given runs, means per kind of pair, bootstrap intervals and
#     the dependence on tau.
#
# Every number of one call refers to the same comments: those all given runs have annotated.

import logging
from itertools import combinations

import numpy as np
from openai import OpenAIError
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from radar.analysis import metrics
from radar.config import setting
from radar.db.models.annotation import Annotation, AnnotationRun, CriterionMention, Sample
from radar.db.models.mapping import Embedding, EmbeddingConfig
from radar.mapping import embed
from radar.mapping.map import EMBED_BATCH_SIZE, VECTOR_DTYPE, hash_input
from radar.provenance import get_code_version

logger = logging.getLogger(__name__)

TAU = setting('comparison', 'tau')
TAU_GRID = setting('comparison', 'tau_grid')
BOOTSTRAP_REPETITIONS = setting('comparison', 'bootstrap_repetitions')
CONFIDENCE_LEVEL = setting('comparison', 'confidence_level')
SEED = setting('comparison', 'seed')

HARD_METRICS = ['precision', 'recall', 'f1', 'jaccard']          # with the threshold tau
SOFT_METRICS = ['soft_precision', 'soft_recall', 'soft_f1']      # without a threshold
# precision and recall need a reference; between two runs of the same kind they only swap
# when the runs swap, so they are reported for LLM-human pairs only
DIRECTED_METRICS = ['precision', 'recall', 'soft_precision', 'soft_recall']
PAIR_GROUPS = ['llm-llm', 'human-human', 'llm-human']
LOOKUP_CHUNK = 500  # hashes per query of the embedding cache (SQLite limits the variables of a statement)


def compare_runs(session, run_ids, tau=TAU, tau_grid=None, embedding_provider=None, template=None,
                 repetitions=BOOTSTRAP_REPETITIONS, seed=SEED, level=CONFIDENCE_LEVEL):
    """Compare annotation runs on the posts all of them have annotated.

    :param run_ids: two or more annotation runs (LLM or human), of the same topic
    :param tau: similarity from which two labels count as the same criterion
    :param tau_grid: further values of tau for the sensitivity table; None = no table
    :param embedding_provider: entry of [embedding.providers]; None = the default of the config
    :param template: entry of [embedding.templates]; None = the default of the config
    :param repetitions: bootstrap resamples; 0 = no intervals
    :param level: confidence level of the intervals, e.g. 0.95
    :return: dict with
        'meta'         tau, embedding, code_version, run_ids, common_posts, bootstrap settings
        'runs'         per run: kind, name, sample, prompt, share of comments with criteria
        'pairs'        per pair of runs: counts, 'values' {statistic: value}, 'ci' {statistic: (low, high)}
        'alpha'        Krippendorff's alpha for all runs, the LLM runs and the human runs ('values', 'ci')
        'groups'       means over the pairs of a kind (llm-llm, human-human, llm-human), 'values' and 'ci'
        'sensitivity'  per tau of the grid: the threshold metrics of every pair and group
        'comments'     one row per pair and common post
    Statistics are named 'kappa', 'agreement', 'macro_<metric>' and 'micro_<metric>'.
    """
    run_ids = sorted(set(run_ids))
    if len(run_ids) < 2:
        raise ValueError('a comparison needs at least two different annotation runs')
    if not 0 < level < 1:
        raise ValueError(f'the confidence level must lie between 0 and 1, not {level}')
    provider = embedding_provider or embed.DEFAULT_PROVIDER
    template = template or embed.DEFAULT_TEMPLATE
    pattern = embed.template(template)
    model = embed.model_id(provider)
    code_version = get_code_version(allow_dirty=True)  # nothing is stored; a dirty tree is marked, not refused

    runs, topic = load_runs(session, run_ids)
    labels = load_labels(session, run_ids)
    posts = sorted(set.intersection(*(set(labels[run_id]) for run_id in run_ids)))
    if not posts:
        raise ValueError(f'annotation runs {run_ids} have no annotated post in common')
    for run in runs:
        own = labels[run['run_id']]
        run['annotated'] = len(own)
        run['with_criteria'] = sum(1 for found in own.values() if found)
        run['common_with_criteria'] = sum(1 for post in posts if own[post])

    needed = sorted({label for run_id in run_ids for post in posts for label in labels[run_id][post]})
    vectors, cached = embed_labels(session, needed, topic, provider, pattern)

    kinds = {run['run_id']: run['kind'] for run in runs}
    pairs = []
    for first, second in combinations(run_ids, 2):
        run_a, run_b, group, reference = orient(first, second, kinds)
        pair = match_pair(labels[run_a], labels[run_b], posts, vectors)
        pair.update(run_a=run_a, run_b=run_b, group=group, reference=reference)
        pairs.append(pair)
    pairs.sort(key=lambda pair: (PAIR_GROUPS.index(pair['group']), pair['run_a'], pair['run_b']))
    alpha_groups = {'all': run_ids,
                    'llm': [run_id for run_id in run_ids if kinds[run_id] == 'llm'],
                    'human': [run_id for run_id in run_ids if kinds[run_id] == 'human']}
    alpha_groups = {name: members for name, members in alpha_groups.items()
                    if len(members) >= 2 and (name == 'all' or len(members) < len(run_ids))}

    quantities = Quantities()
    for pair in pairs:
        add_pair_quantities(quantities, pair, tau)
    for name, members in alpha_groups.items():
        ratings = [[bool(labels[run_id][post]) for run_id in members] for post in posts]
        quantities.add(('coincidences', name), metrics.coincidences(ratings, categories=[False, True]))

    matrix = quantities.matrix()
    point = {key: value[0] for key, value in
             statistics(quantities.split(matrix.sum(axis=0, keepdims=True)), pairs, alpha_groups).items()}
    intervals = {}
    if repetitions:
        resampled = statistics(quantities.split(metrics.bootstrap_sums(matrix, repetitions, seed)),
                               pairs, alpha_groups)
        intervals = {key: metrics.percentile_interval(values, level) for key, values in resampled.items()}

    def collect(scope, names):
        """The statistics of one pair or group as ({name: value}, {name: (low, high)})."""
        values = {name: float(point[scope, name]) for name in names}
        return values, {name: intervals[scope, name] for name in names if (scope, name) in intervals}

    result = {
        'meta': {'run_ids': run_ids, 'topic': topic, 'tau': tau, 'tau_grid': sorted(set(tau_grid or [])),
                 'common_posts': len(posts),
                 'embedding': {'provider': provider, 'model': model, 'template': template, 'pattern': pattern,
                               'labels': len(needed), 'cached': cached},
                 'code_version': code_version,
                 'bootstrap': {'repetitions': repetitions, 'seed': seed, 'level': level}},
        'runs': runs, 'pairs': [], 'alpha': [], 'groups': [], 'sensitivity': [], 'comments': [],
    }
    for pair in pairs:
        has_a, has_b = pair['size_a'] > 0, pair['size_b'] > 0
        values, ci = collect(('pair', pair['run_a'], pair['run_b']), statistic_names(pair['group']))
        result['pairs'].append({
            'run_a': pair['run_a'], 'run_b': pair['run_b'], 'group': pair['group'], 'reference': pair['reference'],
            'both': int((has_a & has_b).sum()), 'only_a': int((has_a & ~has_b).sum()),
            'only_b': int((~has_a & has_b).sum()), 'neither': int((~has_a & ~has_b).sum()),
            'comments': int((has_a | has_b).sum()),  # the comments of level 2
            'values': values, 'ci': ci})
        result['comments'].extend(comment_rows(pair, posts, tau))
    for name, members in alpha_groups.items():
        values, ci = collect(('alpha', name), ['alpha'])
        result['alpha'].append({'group': name, 'run_ids': members, 'values': values, 'ci': ci})
    for group in PAIR_GROUPS:
        members = [pair for pair in pairs if pair['group'] == group]
        if members:
            values, ci = collect(('group', group), statistic_names(group))
            result['groups'].append({'group': group, 'pairs': len(members), 'values': values, 'ci': ci})
    for grid_tau in sorted(set(tau_grid or [])):
        result['sensitivity'].extend(sensitivity_rows(pairs, grid_tau))
    return result


# --- Reading the database ---------------------------------------------------------------------

def load_runs(session, run_ids):
    """The runs as plain dicts (ordered by id) and the name of their common topic.

    Raises if a run does not exist or the runs belong to different topics: the topic is
    part of what is embedded, so their labels would not be comparable.
    """
    found = session.scalars(
        select(AnnotationRun).where(AnnotationRun.id.in_(run_ids)).order_by(AnnotationRun.id)
        .options(selectinload(AnnotationRun.llm_run), selectinload(AnnotationRun.human_run),
                 selectinload(AnnotationRun.prompt_version),
                 selectinload(AnnotationRun.sample).selectinload(Sample.topic))).all()
    missing = sorted(set(run_ids) - {annotation_run.id for annotation_run in found})
    if missing:
        raise ValueError(f'unknown annotation run(s): {", ".join(map(str, missing))}')
    topics = sorted({annotation_run.sample.topic.name for annotation_run in found})
    if len(topics) > 1:
        raise ValueError(f'the annotation runs belong to different topics: {", ".join(topics)}')
    runs = [{'run_id': annotation_run.id,
             'kind': 'llm' if annotation_run.llm_run else 'human',
             'name': annotation_run.llm_run.model if annotation_run.llm_run else annotation_run.human_run.annotator,
             'sample': annotation_run.sample.name,
             'prompt': annotation_run.prompt_version.name}
            for annotation_run in found]
    return runs, topics[0]


def load_labels(session, run_ids):
    """{run_id: {post_id: [label, ...]}} for every annotated post of the runs.

    A post annotated without criteria has an empty list; a post the run has not annotated
    is missing. Labels repeated within a post are counted once (metrics.unique_labels).
    """
    labels = {run_id: {} for run_id in run_ids}
    for run_id, post_id in session.execute(
            select(Annotation.run_id, Annotation.post_id).where(Annotation.run_id.in_(run_ids))):
        labels[run_id][post_id] = []
    for run_id, post_id, label in session.execute(
            select(CriterionMention.run_id, CriterionMention.post_id, CriterionMention.label)
            .where(CriterionMention.run_id.in_(run_ids)).order_by(CriterionMention.id)):
        labels[run_id][post_id].append(label)
    return {run_id: {post_id: metrics.unique_labels(found) for post_id, found in posts.items()}
            for run_id, posts in labels.items()}


def embed_labels(session, labels, topic, provider, pattern):
    """The embedding of every label as {label: vector}, and how many came from the cache.

    The text that is embedded is the rendered pattern, as in the mapping, so both share
    the cache `embedding` (keyed by the hash of that text, per model and pattern). Labels
    that are not cached are embedded now and kept in memory only: this module never writes.
    """
    inputs = {label: embed.render(pattern, topic, label) for label in labels}
    hashes = {label: hash_input(text) for label, text in inputs.items()}
    stored = {}
    config_id = session.scalar(select(EmbeddingConfig.id).where(EmbeddingConfig.model == embed.model_id(provider),
                                                                EmbeddingConfig.template == pattern))
    if config_id is not None:
        wanted = sorted(set(hashes.values()))
        for start in range(0, len(wanted), LOOKUP_CHUNK):
            rows = session.execute(select(Embedding.input_hash, Embedding.vector)
                                   .where(Embedding.config_id == config_id,
                                          Embedding.input_hash.in_(wanted[start:start + LOOKUP_CHUNK])))
            stored.update({input_hash: np.frombuffer(vector, dtype=VECTOR_DTYPE) for input_hash, vector in rows})

    vectors = {label: stored[input_hash] for label, input_hash in hashes.items() if input_hash in stored}
    missing = [label for label in labels if label not in vectors]
    logger.info('%d labels to compare: %d embeddings from the cache, %d computed now (not stored)',
                len(inputs), len(vectors), len(missing))
    for start in range(0, len(missing), EMBED_BATCH_SIZE):
        batch = missing[start:start + EMBED_BATCH_SIZE]
        try:
            computed = embed.embed([inputs[label] for label in batch], provider)
        except KeyError as error:  # embed reads the API key with os.environ[...]
            raise RuntimeError(f'embedding provider {provider!r}: the environment variable {error} is not set') from None
        except OpenAIError as error:
            raise RuntimeError(f'embedding provider {provider!r} failed ({error}); '
                               f'check its entry in the config or choose another one') from error
        vectors.update(zip(batch, computed))
    return vectors, len(inputs) - len(missing)


# --- One pair of runs -------------------------------------------------------------------------

def orient(first, second, kinds):
    """Which run of a pair is A and which is B: (run_a, run_b, group, reference).

    A human run is the reference and becomes B, so precision = share of the LLM's labels
    the human has too, recall = share of the human's labels the LLM found. Two runs of the
    same kind have no reference; the one with the lower id is A.
    """
    if kinds[first] == kinds[second]:
        return first, second, f'{kinds[first]}-{kinds[second]}', None
    run_a, run_b = (first, second) if kinds[first] == 'llm' else (second, first)
    return run_a, run_b, 'llm-human', run_b


def match_pair(labels_a, labels_b, posts, vectors):
    """Everything about one pair that does not depend on tau, one entry per common post.

    :return: dict with
        'size_a', 'size_b'   number of labels per post
        'matched'            similarities of the optimally matched label pairs, one row per
                             post, padded with -inf (a post has min(|A|, |B|) pairs)
        'matches'            the same pairs with their labels: [(label_a, label_b, similarity), ...]
        'labels_a', 'labels_b'
        the soft metrics per post (nan where undefined)
    """
    size_a = np.array([len(labels_a[post]) for post in posts])
    size_b = np.array([len(labels_b[post]) for post in posts])
    matched = np.full((len(posts), max(1, int(np.minimum(size_a, size_b).max()))), -np.inf)
    soft = {name: np.full(len(posts), np.nan) for name in SOFT_METRICS}
    matches = []
    dimension = len(next(iter(vectors.values()))) if vectors else 0
    for index, post in enumerate(posts):
        found_a, found_b = labels_a[post], labels_b[post]
        similarity = metrics.cosine_similarity(
            np.array([vectors[label] for label in found_a]).reshape(len(found_a), dimension),
            np.array([vectors[label] for label in found_b]).reshape(len(found_b), dimension))
        rows, columns, similarities = metrics.best_matching(similarity)
        matched[index, :len(similarities)] = similarities
        matches.append([(found_a[row], found_b[column], float(value))
                        for row, column, value in zip(rows, columns, similarities)])
        for name, value in metrics.soft_metrics(similarity).items():
            soft[name][index] = value
    return {'size_a': size_a, 'size_b': size_b, 'matched': matched, 'matches': matches,
            'labels_a': [labels_a[post] for post in posts], 'labels_b': [labels_b[post] for post in posts], **soft}


def comment_values(pair, tau):
    """Per common post the hits at tau and all metrics of the comment (nan where undefined).

    Posts where both runs found no criterion have no content metrics at all (all nan):
    they are counted on level 1 only.
    """
    hits = (pair['matched'] >= tau - metrics.HIT_TOLERANCE).sum(axis=1)
    values = metrics.set_metrics(hits, pair['size_a'], pair['size_b'])
    values.update({name: pair[name] for name in SOFT_METRICS})
    values['hits'] = hits
    return values


def comment_rows(pair, posts, tau):
    """One row per common post for the detailed output."""
    values = comment_values(pair, tau)
    directed = pair['reference'] is not None
    rows = []
    for index, post in enumerate(posts):
        row = {'run_a': pair['run_a'], 'run_b': pair['run_b'], 'group': pair['group'],
               'reference': pair['reference'], 'post_id': post,
               'labels_a': pair['labels_a'][index], 'labels_b': pair['labels_b'][index],
               'matches': pair['matches'][index], 'hits': int(values['hits'][index])}
        for name in HARD_METRICS + SOFT_METRICS:
            value = float(values[name][index])
            row[name] = None if np.isnan(value) or (name in DIRECTED_METRICS and not directed) else value
        rows.append(row)
    return rows


# --- Statistics as functions of sums ----------------------------------------------------------

class Quantities:
    """Per-comment quantities, kept as the columns of one matrix (comments x columns).

    Every statistic of the comparison is a function of sums over the comments (a mean is
    a sum divided by a count, kappa is computed from the four cells of a table, ...). So
    the same function can evaluate the real data (the column sums) and all bootstrap
    resamples at once (their column sums, see metrics.bootstrap_sums).
    """

    def __init__(self):
        self.columns = {}

    def add(self, key, values):
        values = np.asarray(values, dtype=float)
        self.columns[key] = values.reshape(len(values), -1)

    def matrix(self):
        return np.hstack(list(self.columns.values()))

    def split(self, sums):
        """Sums of the whole matrix (rows = resamples) back into {key: sums of its columns}."""
        result, start = {}, 0
        for key, values in self.columns.items():
            result[key] = sums[:, start:start + values.shape[1]]
            start += values.shape[1]
        return result


def add_pair_quantities(quantities, pair, tau):
    """What the statistics of one pair are computed from, per common post."""
    key = (pair['run_a'], pair['run_b'])
    has_a, has_b = pair['size_a'] > 0, pair['size_b'] > 0
    # level 1: which of the four cells (A yes/no, B yes/no) the post falls into
    quantities.add(('table', key), np.eye(4)[2 * has_a + has_b])
    values = comment_values(pair, tau)
    for name in HARD_METRICS + SOFT_METRICS:
        defined = ~np.isnan(values[name])
        quantities.add(('value', key, name), np.where(defined, values[name], 0.0))  # macro: sum of the values ...
        quantities.add(('defined', key, name), defined)                             # ... divided by their number
    # micro: hits and label counts are summed first
    quantities.add(('hits', key), values['hits'])
    quantities.add(('size_a', key), pair['size_a'])
    quantities.add(('size_b', key), pair['size_b'])
    # micro without threshold: every label's best similarity (mean x number of labels = their sum)
    quantities.add(('best_a', key), np.nan_to_num(pair['soft_precision']) * pair['size_a'])
    quantities.add(('best_b', key), np.nan_to_num(pair['soft_recall']) * pair['size_b'])


def statistics(sums, pairs, alpha_groups):
    """All statistics from sums over comments; every value is an array with one entry per row of the sums.

    Keys: (('pair', run_a, run_b), name), (('group', group), name) and (('alpha', group), 'alpha').
    """
    result = {}
    for pair in pairs:
        key = (pair['run_a'], pair['run_b'])
        scope = ('pair', *key)
        table = sums['table', key].reshape(-1, 2, 2)
        result[scope, 'kappa'] = np.atleast_1d(metrics.kappa_from_table(table))
        result[scope, 'agreement'] = metrics.ratio(table[:, 0, 0] + table[:, 1, 1], table.sum(axis=(1, 2)))
        for name in HARD_METRICS + SOFT_METRICS:
            result[scope, f'macro_{name}'] = metrics.ratio(sums['value', key, name][:, 0],
                                                           sums['defined', key, name][:, 0])
        size_a, size_b = sums['size_a', key][:, 0], sums['size_b', key][:, 0]
        micro = metrics.set_metrics(sums['hits', key][:, 0], size_a, size_b)
        micro['soft_precision'] = metrics.ratio(sums['best_a', key][:, 0], size_a)
        micro['soft_recall'] = metrics.ratio(sums['best_b', key][:, 0], size_b)
        micro['soft_f1'] = metrics.harmonic_mean(micro['soft_precision'], micro['soft_recall'])
        for name in HARD_METRICS + SOFT_METRICS:
            result[scope, f'micro_{name}'] = np.atleast_1d(micro[name])
    for name in alpha_groups:
        result[('alpha', name), 'alpha'] = np.atleast_1d(
            metrics.alpha_from_coincidences(sums['coincidences', name].reshape(-1, 2, 2)))
    for group in PAIR_GROUPS:
        members = [('pair', pair['run_a'], pair['run_b']) for pair in pairs if pair['group'] == group]
        for name in statistic_names(group) if members else []:
            # mean over the pairs of the group; in a resample all pairs see the same comments
            result[('group', group), name] = np.mean([result[member, name] for member in members], axis=0)
    return result


def statistic_names(group):
    """The statistics reported for a pair or group of this kind."""
    names = HARD_METRICS + SOFT_METRICS
    if group != 'llm-human':
        names = [name for name in names if name not in DIRECTED_METRICS]
    return ['kappa', 'agreement', *(f'macro_{name}' for name in names), *(f'micro_{name}' for name in names)]


def sensitivity_rows(pairs, tau):
    """The threshold metrics of every pair and group at another tau (no intervals)."""
    rows = []
    by_group = {}
    for pair in pairs:
        values = comment_values(pair, tau)
        micro = metrics.set_metrics(values['hits'].sum(), pair['size_a'].sum(), pair['size_b'].sum())
        names = [name for name in HARD_METRICS if pair['reference'] is not None or name not in DIRECTED_METRICS]
        row = {f'macro_{name}': metrics.mean_defined(values[name]) for name in names}
        row.update({f'micro_{name}': float(micro[name]) for name in names})
        rows.append({'tau': tau, 'group': pair['group'], 'run_a': pair['run_a'], 'run_b': pair['run_b'],
                     'values': row})
        by_group.setdefault(pair['group'], []).append(row)
    for group in PAIR_GROUPS:
        if group in by_group:
            members = by_group[group]
            rows.append({'tau': tau, 'group': group, 'run_a': None, 'run_b': None,
                         'values': {name: float(np.mean([member[name] for member in members]))
                                    for name in members[0]}})
    return rows
