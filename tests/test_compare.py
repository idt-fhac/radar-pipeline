import csv
import math
from datetime import datetime, timezone

import numpy as np
import pytest
from sqlalchemy import func, select

from radar.analysis import compare, metrics, report
from radar.analysis.compare import compare_runs
from radar.db.models.annotation import (Annotation, AnnotationRun, CriterionMention, HumanRun, LlmRun,
                                        PromptVersion, Sample)
from radar.db.models.collection import Post
from radar.db.models.mapping import Embedding, EmbeddingConfig
from radar.mapping import embed
from radar.mapping.map import VECTOR_DTYPE, hash_input

# Embeddings of the labels used below: different criteria are orthogonal (cosine 0),
# 'Batterie' is close to 'Akku' (cosine 0.9).
VECTORS = {
    'Reichweite': [1, 0, 0, 0, 0, 0],
    'Preis': [0, 1, 0, 0, 0, 0],
    'Ladezeit': [0, 0, 1, 0, 0, 0],
    'Umwelt': [0, 0, 0, 1, 0, 0],
    'Akku': [0, 0, 0, 0, 1, 0],
    'Batterie': [0, 0, 0, 0, 0.9, (1 - 0.81) ** 0.5],
}
POSTS = ['p1', 'p2', 'p3', 'p4', 'p5', 'p6']
OPTIONS = {'template': 'label', 'repetitions': 0}  # the embedded text is the label itself; no intervals


@pytest.fixture
def embedded(monkeypatch):
    """Replaces the embedding model by VECTORS; returns the list of texts that were embedded."""
    calls = []

    def fake_embed(texts, provider=None):
        calls.extend(texts)
        return np.array([VECTORS[text] for text in texts], dtype=np.float32)

    monkeypatch.setattr(embed, 'embed', fake_embed)
    monkeypatch.setattr(compare, 'get_code_version', lambda allow_dirty=False: 'test-version')
    return calls


@pytest.fixture
def Session(database, Corpus, embedded):
    """One video with the comments p1 to p6, a sample and a prompt version."""
    with database() as session:
        corpus = Corpus(session, topic='Elektroautos')
        video = corpus.video('v1')
        for external_id in POSTS:
            corpus.comment(video, f'Kommentar {external_id}', external_id=external_id)
        session.add(Sample(name='s', topic=corpus.topic, definition={}, code_version='x',
                           created_at=datetime(2026, 11, 2, tzinfo=timezone.utc), posts=[], subsets=[]))
        session.add(PromptVersion(name='p', text='t', hash='h'))
        session.commit()
    return database


def add_run(session, kind, annotations, sample='s'):
    """An annotation run: annotations = {external id of the post: [label, ...]}; returns its id.

    A post with [] is annotated without criteria, a post that is left out is not annotated.
    """
    annotation_run = AnnotationRun(sample_id=session.scalar(select(Sample.id).where(Sample.name == sample)),
                                   prompt_version_id=session.scalar(select(PromptVersion.id)),
                                   code_version='x', started_at=datetime.now(timezone.utc))
    if kind == 'llm':
        annotation_run.llm_run = LlmRun(model='qwen', temperature=0.0, batch_size=20, context_strategy='text',
                                        params={})
    else:
        annotation_run.human_run = HumanRun(annotator=kind)
    session.add(annotation_run)
    session.flush()
    post_ids = dict(session.execute(select(Post.external_id, Post.id)).all())
    for external_id, labels in annotations.items():
        session.add(Annotation(run_id=annotation_run.id, post_id=post_ids[external_id], stance='pro',
                               criterion_mentions=[
                                   CriterionMention(run_id=annotation_run.id, post_id=post_ids[external_id],
                                                    label=label) for label in labels]))
    session.commit()
    return annotation_run.id


LLM = {'p1': ['Reichweite', 'Preis'], 'p2': [], 'p3': ['Preis'], 'p4': [], 'p5': ['Akku'], 'p6': ['Preis']}
HUMAN = {'p1': ['Reichweite', 'Ladezeit'], 'p2': [], 'p3': [], 'p4': ['Umwelt'], 'p5': ['Batterie']}  # p6 open


def approx(expected):
    return pytest.approx(expected, nan_ok=True)


# --- one LLM run against one human run, worked by hand -----------------------------------------

def test_two_runs_worked_by_hand(Session):
    with Session() as session:
        llm = add_run(session, 'llm', LLM)
        human = add_run(session, 'Anna', HUMAN)
        result = compare_runs(session, [llm, human], tau=0.8, **OPTIONS)

    assert result['meta']['common_posts'] == 5  # p6 is annotated by the LLM only
    assert [(run['run_id'], run['kind'], run['name']) for run in result['runs']] == [
        (llm, 'llm', 'qwen'), (human, 'human', 'Anna')]
    assert [(run['annotated'], run['with_criteria'], run['common_with_criteria']) for run in result['runs']] == [
        (6, 4, 3), (5, 3, 3)]

    [pair] = result['pairs']
    assert (pair['run_a'], pair['run_b'], pair['group'], pair['reference']) == (llm, human, 'llm-human', human)

    # level 1 on the 5 common posts:  LLM yes: p1 p3 p5,  human yes: p1 p4 p5
    assert (pair['both'], pair['only_a'], pair['only_b'], pair['neither']) == (2, 1, 1, 1)
    values = pair['values']
    assert values['agreement'] == approx(3 / 5)
    # p_e = 3/5 * 3/5 + 2/5 * 2/5 = 13/25;  kappa = (15/25 - 13/25) / (12/25)
    assert values['kappa'] == approx(1 / 6)
    assert values['kappa'] == approx(metrics.cohen_kappa([1, 0, 1, 0, 1], [1, 0, 0, 1, 1]))

    # level 2 on the 4 posts where at least one side has criteria (p2 is left out):
    #   p1  {Reichweite, Preis} vs {Reichweite, Ladezeit}   m = 1   P 1/2  R 1/2  F1 1/2  J 1/3
    #   p3  {Preis}             vs {}                       m = 0   P 0    R -    F1 0    J 0
    #   p4  {}                  vs {Umwelt}                 m = 0   P -    R 0    F1 0    J 0
    #   p5  {Akku}              vs {Batterie} (cos 0.9)     m = 1   P 1    R 1    F1 1    J 1
    assert pair['comments'] == 4
    assert values['macro_f1'] == approx((1 / 2 + 0 + 0 + 1) / 4)
    assert values['macro_jaccard'] == approx((1 / 3 + 0 + 0 + 1) / 4)
    assert values['macro_precision'] == approx((1 / 2 + 0 + 1) / 3)  # p4 has no precision
    assert values['macro_recall'] == approx((1 / 2 + 0 + 1) / 3)     # p3 has no recall
    # micro: 2 hits, 4 labels of the LLM, 4 labels of the human
    assert values['micro_precision'] == approx(2 / 4)
    assert values['micro_recall'] == approx(2 / 4)
    assert values['micro_f1'] == approx(2 * 2 / (4 + 4))
    assert values['micro_jaccard'] == approx(2 / (4 + 4 - 2))
    # without threshold: best counterpart per label. p1: 1 and 0 on both sides, p5: 0.9
    assert values['macro_soft_precision'] == approx((1 / 2 + 0 + 0.9) / 3)
    assert values['macro_soft_recall'] == approx((1 / 2 + 0 + 0.9) / 3)
    assert values['macro_soft_f1'] == approx((1 / 2 + 0 + 0 + 0.9) / 4)
    assert values['micro_soft_precision'] == approx((1 + 0 + 0 + 0.9) / 4)
    assert values['micro_soft_f1'] == approx((1 + 0 + 0 + 0.9) / 4)

    [alpha] = result['alpha']
    assert (alpha['group'], alpha['run_ids']) == ('all', [llm, human])
    assert alpha['values']['alpha'] == approx(metrics.krippendorff_alpha(
        [(True, True), (False, False), (True, False), (False, True), (True, True)]))

    [group] = result['groups']  # a single pair: the group mean is the pair
    assert (group['group'], group['pairs']) == ('llm-human', 1)
    assert group['values'] == approx(values)


def test_rows_per_comment_show_the_labels_the_matching_and_the_metrics(Session):
    with Session() as session:
        llm = add_run(session, 'llm', LLM)
        human = add_run(session, 'Anna', HUMAN)
        result = compare_runs(session, [llm, human], tau=0.8, **OPTIONS)
        post_ids = dict(session.execute(select(Post.external_id, Post.id)).all())

    rows = {row['post_id']: row for row in result['comments']}
    assert set(rows) == {post_ids[external_id] for external_id in ['p1', 'p2', 'p3', 'p4', 'p5']}
    first = rows[post_ids['p1']]
    assert (first['labels_a'], first['labels_b']) == (['Reichweite', 'Preis'], ['Reichweite', 'Ladezeit'])
    assert [(a, b, round(similarity, 6)) for a, b, similarity in first['matches']] == [
        ('Reichweite', 'Reichweite', 1.0), ('Preis', 'Ladezeit', 0.0)]  # matched, but below tau: no hit
    assert (first['hits'], first['precision'], first['recall'], first['f1']) == (1, 0.5, 0.5, 0.5)
    assert first['jaccard'] == approx(1 / 3)

    neither = rows[post_ids['p2']]  # both without criteria: counted on level 1 only
    assert all(neither[name] is None for name in compare.HARD_METRICS + compare.SOFT_METRICS)
    only_llm = rows[post_ids['p3']]
    assert (only_llm['precision'], only_llm['recall'], only_llm['f1'], only_llm['jaccard']) == (0, None, 0, 0)
    only_human = rows[post_ids['p4']]
    assert (only_human['precision'], only_human['recall'], only_human['f1']) == (None, 0, 0)
    close = rows[post_ids['p5']]
    assert close['matches'] == [('Akku', 'Batterie', approx(0.9))]
    assert (close['hits'], close['f1'], close['soft_f1']) == (1, 1, approx(0.9))


# --- tau ---------------------------------------------------------------------------------------

def test_tau_decides_whether_similar_labels_are_a_hit(Session):
    with Session() as session:
        llm = add_run(session, 'llm', LLM)
        human = add_run(session, 'Anna', HUMAN)
        loose = compare_runs(session, [llm, human], tau=0.8, **OPTIONS)['pairs'][0]['values']
        strict = compare_runs(session, [llm, human], tau=0.95, **OPTIONS)['pairs'][0]['values']
        exact = compare_runs(session, [llm, human], tau=1.0, **OPTIONS)['pairs'][0]['values']

    assert loose['micro_f1'] == approx(2 * 2 / 8)
    assert strict['micro_f1'] == approx(2 * 1 / 8)  # Akku/Batterie (0.9) no longer counts
    assert exact['micro_f1'] == approx(2 * 1 / 8)   # the identical label still does
    for name in ['kappa', 'macro_soft_f1', 'micro_soft_precision']:  # do not depend on tau
        assert loose[name] == approx(strict[name])


def test_sensitivity_table_repeats_the_threshold_metrics_for_every_tau(Session):
    with Session() as session:
        llm = add_run(session, 'llm', LLM)
        human = add_run(session, 'Anna', HUMAN)
        result = compare_runs(session, [llm, human], tau=0.8, tau_grid=[0.95, 0.5, 0.8, 0.8], **OPTIONS)

    assert result['meta']['tau_grid'] == [0.5, 0.8, 0.95]
    pair_rows = {row['tau']: row['values'] for row in result['sensitivity'] if row['run_a'] is not None}
    group_rows = {row['tau']: row['values'] for row in result['sensitivity'] if row['run_a'] is None}
    assert set(pair_rows) == set(group_rows) == {0.5, 0.8, 0.95}
    assert set(pair_rows[0.8]) == {f'{kind}_{name}' for kind in ['macro', 'micro'] for name in compare.HARD_METRICS}
    main = result['pairs'][0]['values']
    assert pair_rows[0.8] == approx({name: main[name] for name in pair_rows[0.8]})  # the same numbers as above
    assert [pair_rows[tau]['micro_f1'] for tau in [0.5, 0.8, 0.95]] == approx([0.5, 0.5, 0.25])
    assert group_rows[0.95] == approx(pair_rows[0.95])
    with Session() as session:  # without a grid there is no table
        assert compare_runs(session, [llm, human], **OPTIONS)['sensitivity'] == []


# --- several runs: pairs, groups, alpha --------------------------------------------------------

@pytest.fixture
def three_runs(Session):
    """A human run (lowest id) and two LLM runs on p1 to p5."""
    with Session() as session:
        human = add_run(session, 'Anna', HUMAN)
        first = add_run(session, 'llm', LLM)
        second = add_run(session, 'llm', {'p1': ['Reichweite'], 'p2': ['Preis'], 'p3': ['Preis'], 'p4': [],
                                          'p5': ['Batterie']})
    return Session, human, first, second


def test_every_pair_is_compared_and_the_human_is_always_the_reference(three_runs):
    Session, human, first, second = three_runs
    with Session() as session:
        result = compare_runs(session, [second, human, first, first], tau=0.8, **OPTIONS)

    assert result['meta']['run_ids'] == [human, first, second]
    assert [(pair['run_a'], pair['run_b'], pair['group'], pair['reference']) for pair in result['pairs']] == [
        (first, second, 'llm-llm', None), (first, human, 'llm-human', human), (second, human, 'llm-human', human)]

    symmetric = result['pairs'][0]
    assert not any('precision' in name or 'recall' in name for name in symmetric['values'])
    assert {'kappa', 'macro_f1', 'macro_jaccard', 'micro_f1', 'micro_jaccard', 'macro_soft_f1'} <= set(
        symmetric['values'])
    # first {R, P} {} {P} {} {Akku}  vs  second {R} {P} {P} {} {Batterie}:  hits 1 0 1 - 1
    assert symmetric['comments'] == 4
    assert symmetric['values']['macro_f1'] == approx((2 / 3 + 0 + 1 + 1) / 4)
    assert symmetric['values']['micro_jaccard'] == approx(3 / (4 + 4 - 3))
    assert all(row['precision'] is None and row['recall'] is None
               for row in result['comments'] if row['reference'] is None)


def test_group_means_average_the_pairs_of_a_kind(three_runs):
    Session, human, first, second = three_runs
    with Session() as session:
        result = compare_runs(session, [human, first, second], tau=0.8, tau_grid=[0.8], **OPTIONS)

    groups = {group['group']: group for group in result['groups']}
    assert {name: group['pairs'] for name, group in groups.items()} == {'llm-llm': 1, 'llm-human': 2}
    with_human = [pair['values'] for pair in result['pairs'] if pair['group'] == 'llm-human']
    for name in ['kappa', 'macro_f1', 'micro_jaccard', 'macro_precision', 'micro_recall', 'macro_soft_f1']:
        assert groups['llm-human']['values'][name] == approx((with_human[0][name] + with_human[1][name]) / 2)
    assert 'macro_precision' not in groups['llm-llm']['values']

    in_grid = {row['group']: row['values'] for row in result['sensitivity'] if row['run_a'] is None}
    assert in_grid['llm-human']['macro_f1'] == approx(groups['llm-human']['values']['macro_f1'])
    assert in_grid['llm-llm']['micro_jaccard'] == approx(groups['llm-llm']['values']['micro_jaccard'])


def test_alpha_for_all_runs_and_for_each_kind_with_several_runs(three_runs):
    Session, human, first, second = three_runs
    with Session() as session:
        result = compare_runs(session, [human, first, second], **OPTIONS)

    alpha = {entry['group']: entry for entry in result['alpha']}
    assert set(alpha) == {'all', 'llm'}  # a single human run has nobody to agree with
    assert alpha['llm']['run_ids'] == [first, second]
    # has criteria?   human: p1 p4 p5,  first: p1 p3 p5,  second: p1 p2 p3 p5
    ratings = [(True, True, True), (False, False, True), (False, True, True), (True, False, False), (True, True, True)]
    assert alpha['all']['values']['alpha'] == approx(metrics.krippendorff_alpha(ratings))
    assert alpha['llm']['values']['alpha'] == approx(metrics.krippendorff_alpha([row[1:] for row in ratings]))


def test_runs_are_compared_on_the_posts_all_of_them_annotated(Session):
    with Session() as session:
        first = add_run(session, 'llm', LLM)                                        # p1 .. p6
        second = add_run(session, 'llm', {'p1': ['Preis'], 'p5': [], 'p6': []})     # incomplete
        human = add_run(session, 'Anna', HUMAN)                                     # p1 .. p5
        assert compare_runs(session, [first, second], **OPTIONS)['meta']['common_posts'] == 3
        result = compare_runs(session, [first, second, human], **OPTIONS)
        assert result['meta']['common_posts'] == 2  # p1 and p5
        assert all(pair['both'] + pair['only_a'] + pair['only_b'] + pair['neither'] == 2 for pair in result['pairs'])
        assert len(result['comments']) == 3 * 2


def test_runs_of_different_samples_meet_on_their_common_posts(Session):
    with Session() as session:
        topic_id = session.scalar(select(Sample.topic_id))
        session.add(Sample(name='subset', topic_id=topic_id, definition={}, code_version='x',
                           created_at=datetime(2026, 11, 3, tzinfo=timezone.utc), posts=[], subsets=[]))
        session.commit()
        llm = add_run(session, 'llm', LLM)
        human = add_run(session, 'Anna', {'p1': ['Reichweite'], 'p3': []}, sample='subset')
        result = compare_runs(session, [llm, human], **OPTIONS)
    assert result['meta']['common_posts'] == 2
    assert [run['sample'] for run in result['runs']] == ['s', 'subset']


def test_labels_repeated_within_a_comment_count_once(Session):
    with Session() as session:
        llm = add_run(session, 'llm', {'p1': ['Preis', 'preis', 'Preis ']})
        human = add_run(session, 'Anna', {'p1': ['Preis']})
        result = compare_runs(session, [llm, human], tau=0.8, **OPTIONS)
    [row] = result['comments']
    assert row['labels_a'] == ['Preis']
    assert (row['hits'], row['precision'], row['recall'], row['jaccard']) == (1, 1, 1, 1)


def test_two_similar_labels_cannot_both_match_the_same_label(Session):
    with Session() as session:
        llm = add_run(session, 'llm', {'p1': ['Akku', 'Batterie']})
        human = add_run(session, 'Anna', {'p1': ['Akku']})
        result = compare_runs(session, [llm, human], tau=0.8, **OPTIONS)
    [row] = result['comments']
    assert (row['hits'], row['precision'], row['recall']) == (1, 0.5, 1)  # 1:1 matching
    assert row['soft_precision'] == approx((1 + 0.9) / 2)                 # the soft variant lets both count


# --- embeddings --------------------------------------------------------------------------------

def test_every_label_is_embedded_once_with_the_rendered_template(Session, embedded):
    with Session() as session:
        llm = add_run(session, 'llm', LLM)
        human = add_run(session, 'Anna', HUMAN)
        result = compare_runs(session, [llm, human], **OPTIONS)
    assert sorted(embedded) == sorted(VECTORS)  # each of the six labels once, although some occur repeatedly
    assert result['meta']['embedding'] == {
        'provider': embed.DEFAULT_PROVIDER, 'model': embed.model_id(embed.DEFAULT_PROVIDER), 'template': 'label',
        'pattern': '{label}', 'labels': 6, 'cached': 0}


def test_only_labels_on_common_posts_are_embedded(Session, embedded):
    with Session() as session:
        llm = add_run(session, 'llm', {'p1': ['Preis'], 'p6': ['Umwelt']})
        human = add_run(session, 'Anna', {'p1': ['Reichweite']})
        compare_runs(session, [llm, human], **OPTIONS)
    assert sorted(embedded) == ['Preis', 'Reichweite']


def test_the_topic_is_part_of_the_embedded_text(Session, embedded, monkeypatch):
    monkeypatch.setitem(VECTORS, 'Elektroautos: Preis', VECTORS['Preis'])
    with Session() as session:
        llm = add_run(session, 'llm', {'p1': ['Preis']})
        human = add_run(session, 'Anna', {'p1': ['Preis']})
        result = compare_runs(session, [llm, human], template='topic_label', repetitions=0)
    assert embedded == ['Elektroautos: Preis']
    assert result['meta']['embedding']['pattern'] == '{topic}: {label}'


def test_cached_embeddings_are_reused_and_nothing_is_written(Session, embedded):
    with Session() as session:
        llm = add_run(session, 'llm', LLM)
        human = add_run(session, 'Anna', HUMAN)
        # the mapping has embedded two labels before, with the same model and pattern;
        # the cached 'Akku' equals 'Batterie', which shows that the cache is really used
        config = EmbeddingConfig(model=embed.model_id(embed.DEFAULT_PROVIDER), template='{label}')
        other = EmbeddingConfig(model='other:model', template='{label}')
        session.add_all([
            Embedding(config=config, input='Akku', input_hash=hash_input('Akku'),
                      vector=np.array(VECTORS['Batterie'], dtype=VECTOR_DTYPE).tobytes()),
            Embedding(config=config, input='Preis', input_hash=hash_input('Preis'),
                      vector=np.array(VECTORS['Preis'], dtype=VECTOR_DTYPE).tobytes()),
            Embedding(config=other, input='Umwelt', input_hash=hash_input('Umwelt'),
                      vector=np.array(VECTORS['Preis'], dtype=VECTOR_DTYPE).tobytes()),  # another model: not ours
        ])
        session.commit()

        def rows():
            return {model.__tablename__: session.scalar(select(func.count()).select_from(model))
                    for model in [Embedding, EmbeddingConfig, Annotation, CriterionMention, AnnotationRun]}
        before = rows()
        result = compare_runs(session, [llm, human], tau=0.95, **OPTIONS)
        assert not session.new and not session.dirty and not session.deleted
        session.commit()
        assert rows() == before

    assert sorted(embedded) == ['Batterie', 'Ladezeit', 'Reichweite', 'Umwelt']
    assert (result['meta']['embedding']['labels'], result['meta']['embedding']['cached']) == (6, 2)
    close = next(row for row in result['comments'] if row['labels_a'] == ['Akku'])
    assert close['matches'] == [('Akku', 'Batterie', approx(1.0))] and close['hits'] == 1


def test_a_failing_embedding_provider_is_a_plain_error(Session, monkeypatch):
    from openai import APIConnectionError
    api_error = APIConnectionError.__new__(APIConnectionError)  # its constructor differs between versions
    Exception.__init__(api_error, 'Connection error.')
    with Session() as session:
        llm = add_run(session, 'llm', LLM)
        human = add_run(session, 'Anna', HUMAN)
        for error, message in [(api_error, 'failed .Connection error'), (KeyError('KI_API_KEY'), 'KI_API_KEY')]:
            def failing(texts, provider=None, error=error):
                raise error
            monkeypatch.setattr(embed, 'embed', failing)
            with pytest.raises(RuntimeError, match=f'embedding provider .*{message}'):  # the CLI prints RuntimeErrors
                compare_runs(session, [llm, human], **OPTIONS)


# --- bootstrap ---------------------------------------------------------------------------------

@pytest.fixture
def many_posts(database, Corpus, embedded):
    """60 comments and two runs that agree on most of them."""
    rng = np.random.default_rng(3)
    names = list(VECTORS)
    with database() as session:
        corpus = Corpus(session)
        video = corpus.video('v1')
        external_ids = [f'c{number}' for number in range(60)]
        for external_id in external_ids:
            corpus.comment(video, 'Kommentar', external_id=external_id)
        session.add(Sample(name='s', topic=corpus.topic, definition={}, code_version='x',
                           created_at=datetime(2026, 11, 2, tzinfo=timezone.utc), posts=[], subsets=[]))
        session.add(PromptVersion(name='p', text='t', hash='h'))
        session.commit()
        first, second = {}, {}
        for external_id in external_ids:
            labels = [str(name) for name in rng.choice(names, size=rng.integers(0, 3), replace=False)]
            first[external_id] = labels
            second[external_id] = labels if rng.random() < 0.7 else [str(rng.choice(names))]
        runs = [add_run(session, 'llm', first), add_run(session, 'llm', second), add_run(session, 'Anna', first)]
    return database, runs


def test_intervals_are_reproducible_and_contain_the_estimate(many_posts):
    Session, runs = many_posts
    options = {'template': 'label', 'repetitions': 300, 'tau': 0.8}
    with Session() as session:
        result = compare_runs(session, runs, seed=1, **options)
        again = compare_runs(session, runs, seed=1, **options)
        other = compare_runs(session, runs, seed=2, **options)

    assert result['meta']['bootstrap'] == {'repetitions': 300, 'seed': 1, 'level': 0.95}
    pair = next(pair for pair in result['pairs'] if pair['group'] == 'llm-llm')
    assert set(pair['ci']) == set(pair['values'])
    for name, value in pair['values'].items():
        low, high = pair['ci'][name]
        assert low <= value <= high and 0 < high - low < 0.5, name
    assert again['pairs'] == result['pairs'] and again['groups'] == result['groups']
    assert other['pairs'][0]['ci'] != result['pairs'][0]['ci']
    assert other['pairs'][0]['values'] == result['pairs'][0]['values']  # the estimate itself has no randomness

    for entry in result['alpha'] + result['groups']:
        for name, value in entry['values'].items():
            low, high = entry['ci'][name]
            assert low - 1e-9 <= value <= high + 1e-9, (entry['group'], name)


def test_identical_runs_have_no_uncertainty(many_posts):
    Session, runs = many_posts
    with Session() as session:
        result = compare_runs(session, [runs[0], runs[2]], template='label', repetitions=100)
    [pair] = result['pairs']  # the human run has the same labels as the first LLM run
    for name in ['kappa', 'macro_f1', 'micro_jaccard', 'macro_soft_f1']:
        assert pair['values'][name] == approx(1.0)
        assert pair['ci'][name] == approx((1.0, 1.0))


def test_a_wider_level_gives_a_wider_interval_and_zero_repetitions_none(many_posts):
    Session, runs = many_posts
    with Session() as session:
        narrow = compare_runs(session, runs[:2], template='label', repetitions=300, level=0.5)['pairs'][0]['ci']
        wide = compare_runs(session, runs[:2], template='label', repetitions=300, level=0.99)['pairs'][0]['ci']
        none = compare_runs(session, runs[:2], template='label', repetitions=0)
    assert wide['macro_f1'][0] < narrow['macro_f1'][0] < narrow['macro_f1'][1] < wide['macro_f1'][1]
    assert none['pairs'][0]['ci'] == {} and none['alpha'][0]['ci'] == {} and none['groups'][0]['ci'] == {}


def test_the_bootstrap_matches_resampling_the_comments_one_by_one(many_posts):
    # the same interval computed the slow, obvious way: draw comments, recompute, repeat
    Session, runs = many_posts
    with Session() as session:
        result = compare_runs(session, runs[:2], template='label', repetitions=2000, seed=5, tau=0.8)
    f1 = np.array([math.nan if row['f1'] is None else row['f1'] for row in result['comments']])
    rng = np.random.default_rng(99)
    means = [metrics.mean_defined(f1[rng.integers(0, len(f1), len(f1))]) for _ in range(2000)]
    low, high = np.percentile(means, [2.5, 97.5])
    assert result['pairs'][0]['ci']['macro_f1'] == pytest.approx((low, high), abs=0.02)


# --- what cannot be compared -------------------------------------------------------------------

def test_comparison_needs_two_known_runs_with_common_posts(Session, Corpus):
    with Session() as session:
        llm = add_run(session, 'llm', {'p1': ['Preis']})
        human = add_run(session, 'Anna', {'p2': ['Preis']})
        with pytest.raises(ValueError, match='at least two'):
            compare_runs(session, [llm, llm], **OPTIONS)
        with pytest.raises(ValueError, match='unknown annotation run.*999'):
            compare_runs(session, [llm, 999], **OPTIONS)
        with pytest.raises(ValueError, match='no annotated post in common'):
            compare_runs(session, [llm, human], **OPTIONS)
        with pytest.raises(ValueError, match='unknown embedding template'):
            compare_runs(session, [llm, human], template='nope')
        with pytest.raises(ValueError, match='unknown embedding provider'):
            compare_runs(session, [llm, human], embedding_provider='nope')
        with pytest.raises(ValueError, match='confidence level'):
            compare_runs(session, [llm, human], level=95)


def test_runs_of_different_topics_are_not_compared(Session, Corpus):
    with Session() as session:
        llm = add_run(session, 'llm', {'p1': ['Preis']})
        other = Corpus(session, topic='Tempolimit', search_term='Tempolimit')
        session.add(Sample(name='other', topic=other.topic, definition={}, code_version='x',
                           created_at=datetime(2026, 11, 3, tzinfo=timezone.utc), posts=[], subsets=[]))
        session.commit()
        human = add_run(session, 'Anna', {'p1': ['Preis']}, sample='other')
        with pytest.raises(ValueError, match='different topics: Elektroautos, Tempolimit'):
            compare_runs(session, [llm, human], **OPTIONS)


def test_runs_without_any_criteria_have_undefined_content_metrics(Session):
    with Session() as session:
        llm = add_run(session, 'llm', {'p1': [], 'p2': []})
        human = add_run(session, 'Anna', {'p1': [], 'p2': []})
        result = compare_runs(session, [llm, human], template='label', repetitions=20)
    [pair] = result['pairs']
    assert (pair['neither'], pair['comments']) == (2, 0)
    assert pair['values']['agreement'] == 1.0
    for name in ['kappa', 'macro_f1', 'micro_jaccard', 'macro_soft_f1']:
        assert math.isnan(pair['values'][name])  # nothing to agree on beyond chance, nothing to match
    assert 'n/a' in report.format_summary(result)


# --- output ------------------------------------------------------------------------------------

def test_summary_names_everything_a_result_depends_on(three_runs):
    Session, human, first, second = three_runs
    with Session() as session:
        result = compare_runs(session, [human, first, second], tau=0.8, tau_grid=[0.7, 0.9], template='label',
                              repetitions=50)
    text = report.format_summary(result)
    assert f'comparison of annotation runs {human}, {first}, {second} on 5 common posts' in text
    assert 'tau 0.8' in text
    assert f'embedding {embed.model_id(embed.DEFAULT_PROVIDER)}, template label' in text
    assert 'code test-version' in text
    assert '50 resamples of the posts, seed 42, 95% interval' in text
    for part in ["Cohen's kappa", "Krippendorff's alpha", 'matrix: macro_f1', 'groups: mean over the pairs',
                 'llm-llm', 'llm-human', 'against the human run as reference', 'sensitivity', '0.7', '0.9']:
        assert part in text, part
    assert text.isascii()  # survives the code page of a redirected Windows console


def test_files_carry_their_provenance_in_every_row(three_runs, tmp_path):
    Session, human, first, second = three_runs
    with Session() as session:
        result = compare_runs(session, [human, first, second], tau=0.8, tau_grid=[0.9], template='label',
                              repetitions=50)
    comments_path, summary_path = report.write_files(result, tmp_path / 'exports' / 'results.csv')
    assert (comments_path.name, summary_path.name) == ('results.csv', 'results.summary.csv')

    def read(path):
        with open(path, encoding='utf-8', newline='') as file:
            return list(csv.DictReader(file))

    origin = {'embedding_model': embed.model_id(embed.DEFAULT_PROVIDER), 'embedding_template': 'label',
              'code_version': 'test-version', 'run_ids': f'{human} {first} {second}', 'common_posts': '5'}
    comments = read(comments_path)
    assert len(comments) == 3 * 5  # pairs x common posts
    for row in comments:
        assert {key: row[key] for key in origin} == origin and row['tau'] == '0.8'
    row = next(row for row in comments if row['labels_a'] == 'Reichweite | Preis' and row['reference'] == str(human))
    assert (row['labels_b'], row['size_a'], row['size_b'], row['hits']) == ('Reichweite | Ladezeit', '2', '2', '1')
    assert row['matches'] == 'Reichweite ~ Reichweite = 1.000 | Preis ~ Ladezeit = 0.000'
    assert (row['precision'], row['f1']) == ('0.5', '0.5')
    assert any(row['f1'] == '' and row['labels_a'] == '' and row['labels_b'] == '' for row in comments)

    summary = read(summary_path)
    for row in summary:
        assert {key: row[key] for key in origin} == origin
        assert (row['bootstrap_repetitions'], row['bootstrap_seed'], row['confidence_level']) == ('50', '42', '0.95')
    assert {row['scope'] for row in summary} == {'run', 'pair', 'alpha', 'group', 'sensitivity-pair',
                                                 'sensitivity-group'}
    assert {row['tau'] for row in summary if row['scope'].startswith('sensitivity')} == {'0.9'}
    assert {row['tau'] for row in summary if not row['scope'].startswith('sensitivity')} == {'0.8'}
    kappa = next(row for row in summary if (row['scope'], row['statistic'], row['group']) == ('group', 'kappa',
                                                                                                'llm-human'))
    assert float(kappa['ci_low']) <= float(kappa['ci_high']) and kappa['value'] != ''
    macro_f1 = next(row for row in summary if (row['scope'], row['statistic'], row['run_a'], row['run_b']) == (
        'pair', 'macro_f1', str(first), str(second)))
    assert float(macro_f1['value']) == approx((2 / 3 + 0 + 1 + 1) / 4)
