# report.py — turns the result of compare.compare_runs into text and CSV files. No database,
# no computation: only formatting.

import csv
import math
import re
from pathlib import Path

from radar.analysis.compare import HARD_METRICS

MATRIX_STATISTICS = ['kappa', 'macro_f1', 'macro_jaccard']
UNDEFINED = 'n/a'
LABEL_SEPARATOR = ' | '
NUMBER = re.compile(rf'-?\d+(\.\d+)?%?|{UNDEFINED}|')  # 12, 0.512, 35.0%, n/a or an empty cell


def number(value):
    return UNDEFINED if value is None or math.isnan(value) else f'{value:.3f}'


def short_version(code_version):
    """The first 12 characters of the commit, keeping the mark of uncommitted changes."""
    return code_version[:12] + ('-dirty' if code_version.endswith('-dirty') else '')


def with_interval(entry, name):
    """'0.612 [0.570, 0.655]', or the value alone if no interval was computed."""
    interval = (entry.get('ci') or {}).get(name)
    text = number(entry['values'][name])
    return text if interval is None else f'{text} [{number(interval[0])}, {number(interval[1])}]'


def table(header, rows, indent='  '):
    """Lines of a text table: columns of plain numbers right-aligned, everything else left-aligned."""
    rows = [[str(cell) for cell in row] for row in [header, *rows]]
    columns = range(len(header))
    widths = [max(len(row[column]) for row in rows) for column in columns]
    numeric = [all(NUMBER.fullmatch(row[column]) for row in rows[1:]) for column in columns]
    return [indent + '  '.join(cell.rjust(width) if right else cell.ljust(width)
                               for cell, width, right in zip(row, widths, numeric)).rstrip()
            for row in rows]


def provenance(result):
    """What every output carries, so a number can be traced to its inputs."""
    meta = result['meta']
    return {'tau': meta['tau'],
            'embedding_model': meta['embedding']['model'],
            'embedding_template': meta['embedding']['template'],
            'code_version': meta['code_version'],
            'run_ids': ' '.join(map(str, meta['run_ids'])),
            'common_posts': meta['common_posts']}


def format_summary(result):
    """The summary of a comparison as text."""
    meta = result['meta']
    embedding, bootstrap = meta['embedding'], meta['bootstrap']
    posts = meta['common_posts']
    interval = f'{bootstrap["level"]:.0%} interval' if bootstrap['repetitions'] else 'no intervals'
    lines = [
        f'comparison of annotation runs {", ".join(map(str, meta["run_ids"]))} '
        f'on {posts} common posts (topic {meta["topic"]!r})',
        f'  tau {meta["tau"]:g} | embedding {embedding["model"]}, template {embedding["template"]} '
        f'({embedding["cached"]} of {embedding["labels"]} labels from the cache)',
        f'  code {short_version(meta["code_version"])} | '
        f'bootstrap: {bootstrap["repetitions"]} resamples of the posts, seed {bootstrap["seed"]}, {interval}',
        '', 'runs',
    ]
    lines += table(
        ['run', 'kind', 'name', 'sample', 'prompt', 'annotated', 'with criteria', 'share',
         f'of the {posts} common', 'share'],
        [[run['run_id'], run['kind'], run['name'], run['sample'], run['prompt'], run['annotated'],
          run['with_criteria'], f'{run["with_criteria"] / run["annotated"]:.1%}',
          run['common_with_criteria'], f'{run["common_with_criteria"] / posts:.1%}'] for run in result['runs']])

    lines += ['', 'level 1, detection: does a comment have at least one criterion? (all common posts)']
    lines += table(
        ['pair', 'group', 'both', 'only a', 'only b', 'neither', 'agreement', f'Cohen\'s kappa [{interval}]'],
        [[f'{pair["run_a"]} vs {pair["run_b"]}', pair['group'], pair['both'], pair['only_a'], pair['only_b'],
          pair['neither'], number(pair['values']['agreement']), with_interval(pair, 'kappa')]
         for pair in result['pairs']])
    lines += table(
        ["Krippendorff's alpha (nominal)", 'runs', f'alpha [{interval}]'],
        [[entry['group'], ', '.join(map(str, entry['run_ids'])), with_interval(entry, 'alpha')]
         for entry in result['alpha']])

    lines += ['', f'level 2, content: label sets per comment at tau {meta["tau"]:g} '
                  '(comments where at least one of the two runs has criteria)',
              '  macro = mean of the values per comment, micro = from the summed hits and label counts,'
              ' soft = without threshold']
    lines += table(
        ['pair', 'group', 'comments', 'F1 macro', 'Jaccard macro', 'F1 micro', 'Jaccard micro', 'soft F1 macro'],
        [[f'{pair["run_a"]} vs {pair["run_b"]}', pair['group'], pair['comments'],
          with_interval(pair, 'macro_f1'), with_interval(pair, 'macro_jaccard'),
          with_interval(pair, 'micro_f1'), with_interval(pair, 'micro_jaccard'), with_interval(pair, 'macro_soft_f1')]
         for pair in result['pairs']])
    directed = [pair for pair in result['pairs'] if pair['reference'] is not None]
    if directed:
        lines += ['', '  against the human run as reference: precision = share of the LLM\'s labels the human has too,',
                  '  recall = share of the human\'s labels the LLM found']
        lines += table(
            ['llm vs human', 'precision macro', 'recall macro', 'precision micro', 'recall micro',
             'soft precision macro', 'soft recall macro'],
            [[f'{pair["run_a"]} vs {pair["run_b"]}', *(with_interval(pair, name) for name in [
                'macro_precision', 'macro_recall', 'micro_precision', 'micro_recall',
                'macro_soft_precision', 'macro_soft_recall'])] for pair in directed])

    by_pair = {frozenset((pair['run_a'], pair['run_b'])): pair for pair in result['pairs']}
    run_ids = meta['run_ids']
    for name in MATRIX_STATISTICS:
        lines += ['', f'matrix: {name}']
        lines += table(['run', *run_ids],
                       [[row, *('' if row == column else number(by_pair[frozenset((row, column))]['values'][name])
                                for column in run_ids)] for row in run_ids])

    lines += ['', f'groups: mean over the pairs of a kind [{interval}]']
    names = ['kappa', 'macro_f1', 'macro_jaccard', 'micro_f1', 'micro_jaccard', 'macro_soft_f1']
    lines += table(['group', 'pairs', *names],
                   [[group['group'], group['pairs'], *(with_interval(group, name) for name in names)]
                    for group in result['groups']])
    for group in result['groups']:
        if group['group'] == 'llm-human':
            names = ['macro_precision', 'macro_recall', 'micro_precision', 'micro_recall']
            lines += table(['group', *names], [[group['group'], *(with_interval(group, name) for name in names)]])

    grid = sorted({row['tau'] for row in result['sensitivity']})
    if grid:
        lines += ['', 'sensitivity: group means of the threshold metrics by tau']
        for group in result['groups']:
            rows = {row['tau']: row['values'] for row in result['sensitivity']
                    if row['group'] == group['group'] and row['run_a'] is None}
            names = list(rows[grid[0]])
            lines += table([group['group'], *(f'{tau:g}' for tau in grid)],
                           [[name, *(number(rows[tau][name]) for tau in grid)] for name in names])
    return '\n'.join(lines)


def summary_rows(result):
    """The summary in long format: one row per value, with its interval and its provenance."""
    origin = provenance(result)
    bootstrap = result['meta']['bootstrap']
    origin.update(bootstrap_repetitions=bootstrap['repetitions'], bootstrap_seed=bootstrap['seed'],
                  confidence_level=bootstrap['level'])
    rows = []

    def add(scope, statistic, value, interval=None, group=None, run_a=None, run_b=None, tau=None):
        low, high = interval or (None, None)
        rows.append({'scope': scope, 'group': group, 'run_a': run_a, 'run_b': run_b, 'statistic': statistic,
                     'value': value, 'ci_low': low, 'ci_high': high, **origin,
                     **({} if tau is None else {'tau': tau})})

    posts = result['meta']['common_posts']
    for run in result['runs']:
        for statistic, value in [('annotated', run['annotated']), ('with_criteria', run['with_criteria']),
                                 ('share_with_criteria', run['with_criteria'] / run['annotated']),
                                 ('common_with_criteria', run['common_with_criteria']),
                                 ('common_share_with_criteria', run['common_with_criteria'] / posts)]:
            add('run', statistic, value, group=run['kind'], run_a=run['run_id'])
    for pair in result['pairs']:
        where = {'group': pair['group'], 'run_a': pair['run_a'], 'run_b': pair['run_b']}
        for statistic in ['both', 'only_a', 'only_b', 'neither', 'comments']:
            add('pair', statistic, pair[statistic], **where)
        for statistic, value in pair['values'].items():
            add('pair', statistic, value, pair['ci'].get(statistic), **where)
    for entry in result['alpha']:
        add('alpha', 'alpha', entry['values']['alpha'], entry['ci'].get('alpha'), group=entry['group'])
    for group in result['groups']:
        add('group', 'pairs', group['pairs'], group=group['group'])
        for statistic, value in group['values'].items():
            add('group', statistic, value, group['ci'].get(statistic), group=group['group'])
    for row in result['sensitivity']:
        scope = 'sensitivity-group' if row['run_a'] is None else 'sensitivity-pair'
        for statistic, value in row['values'].items():
            add(scope, statistic, value, group=row['group'], run_a=row['run_a'], run_b=row['run_b'], tau=row['tau'])
    return rows


def comment_rows(result):
    """One row per pair and common post, with the labels of both runs and the matched pairs."""
    origin = provenance(result)
    rows = []
    for comment in result['comments']:
        row = {key: comment[key] for key in ['run_a', 'run_b', 'group', 'reference', 'post_id']}
        row['labels_a'] = LABEL_SEPARATOR.join(comment['labels_a'])
        row['labels_b'] = LABEL_SEPARATOR.join(comment['labels_b'])
        row['size_a'], row['size_b'] = len(comment['labels_a']), len(comment['labels_b'])
        row['matches'] = LABEL_SEPARATOR.join(f'{label_a} ~ {label_b} = {similarity:.3f}'
                                              for label_a, label_b, similarity in comment['matches'])
        row['hits'] = comment['hits']
        row.update({name: comment[name] for name in [*HARD_METRICS, 'soft_precision', 'soft_recall', 'soft_f1']})
        rows.append({**row, **origin})
    return rows


def write_csv(rows, path):
    """Write dict rows as CSV (UTF-8); None becomes an empty cell. Creates the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_files(result, path):
    """Write the detailed rows to `path` and the summary next to it; returns both paths.

    results.csv -> results.csv (one row per pair and post) and results.summary.csv.
    """
    path = Path(path)
    summary_path = path.with_name(f'{path.stem}.summary{path.suffix}')
    return write_csv(comment_rows(result), path), write_csv(summary_rows(result), summary_path)
