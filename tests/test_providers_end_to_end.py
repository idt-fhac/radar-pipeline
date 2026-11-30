# A whole LLM run per provider, as the example config describes it: config -> llm_client
# -> backend -> SDK -> answer -> database. Only the last step is faked: the client of the SDK.

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import func, select

from radar.annotation import llm_client, prompts, run_llm
from radar.annotation.backends import create_backend
from radar.annotation.run_llm import load_run
from radar.config import EXAMPLE_FILE, load
from radar.db.models.annotation import Annotation, Batch, CriterionMention, Sample
from radar.db.models.collection import Post

PROMPT = 'extraction_test'
EXAMPLE = load(EXAMPLE_FILE)  # the config of the repository, whatever a local config.toml says
PROVIDERS = EXAMPLE['llm']['providers']
COMMENTS = ['Die Reichweite im Winter ist ein Witz.', 'Laden zu Hause ist billig.', 'So ein Schwachsinn.']


@pytest.fixture
def Session(database, Corpus, tmp_path, monkeypatch):
    """A database with three comments in the sample 's3'; prompt and code version are fixed."""
    (tmp_path / 'prompts').mkdir()
    (tmp_path / 'prompts' / f'{PROMPT}.txt').write_text('Kommentare zum Thema „{THEMA}“.', encoding='utf-8')
    monkeypatch.setattr(prompts, 'ROOT', tmp_path)
    monkeypatch.setattr(run_llm, 'get_code_version', lambda allow_dirty=False: 'test-version')
    with database() as session:
        corpus = Corpus(session, topic='Elektroautos')
        video = corpus.video('v1', title='Reichweite & Verbrauch im Test')
        comments = [corpus.comment(video, text) for text in COMMENTS]
        session.add(Sample(name='s3', topic=corpus.topic, definition={}, code_version='test-version',
                           created_at=datetime(2026, 11, 2, tzinfo=timezone.utc), posts=comments, subsets=[]))
        session.commit()
    return database


def use_example_provider(monkeypatch, name, backend):
    """Make the provider exactly what config.example.toml says, with the given backend object."""
    monkeypatch.setitem(llm_client.PROVIDERS, name, PROVIDERS[name])
    monkeypatch.setitem(llm_client._backends, name, backend)


def answer_for(user_message):
    """The JSON a model would answer for the comments of a user message: one criterion for the first."""
    items = json.loads(user_message)
    results = [{'id': item['id'], 'position': 'unklar', 'kriterien': []} for item in items]
    results[0] = {'id': items[0]['id'], 'position': 'dagegen', 'kriterien': [
        {'kriterium': 'Reichweite', 'sentiment': 'negativ', 'zitat': 'Reichweite im Winter ist ein Witz'}]}
    return json.dumps({'ergebnisse': results}, ensure_ascii=False)


def check_database(Session, run_id):
    """What every provider must leave behind: one annotation per comment, the criterion with its quote."""
    with Session() as session:
        assert session.scalar(select(func.count()).select_from(Annotation)) == len(COMMENTS)
        mention = session.scalar(select(CriterionMention))
        assert (mention.run_id, mention.label, mention.sentiment, mention.quote) == (
            run_id, 'Reichweite', 'negative', 'Reichweite im Winter ist ein Witz')
        first = session.scalar(select(Post.id).where(Post.text == COMMENTS[0]))
        assert session.get(Annotation, (run_id, first)).stance == 'contra'
        assert list(session.scalars(select(Batch.status))) == ['done']


# --- Qwen through an OpenAI-compatible API ----------------------------------------------------

class OpenAIClient:
    """Stands in for the client of the OpenAI SDK: records the calls and streams the answer in two chunks."""

    def __init__(self, model):
        self.model = model
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        text = answer_for(kwargs['messages'][1]['content'])

        def chunk(content=None, reasoning=None, finish_reason=None, usage=None):
            choices = [] if usage else [SimpleNamespace(delta=SimpleNamespace(content=content, reasoning=reasoning),
                                                        finish_reason=finish_reason)]
            return SimpleNamespace(model=self.model, choices=choices, usage=usage)
        usage = SimpleNamespace(model_dump=lambda mode: {'prompt_tokens': 700, 'completion_tokens': 300})
        return [chunk(reasoning='Ich denke nach.'), chunk(content=text[:20]), chunk(content=text[20:]),
                chunk(finish_reason='stop'), chunk(usage=usage)]


@pytest.mark.parametrize('name', ['idt', 'kiconnect'])
def test_qwen_provider_run(Session, monkeypatch, name):
    backend = create_backend(PROVIDERS[name], 'test-key', timeout=5, max_retries=0)
    backend.client = client = OpenAIClient(model=PROVIDERS[name]['default_model'])
    use_example_provider(monkeypatch, name, backend)

    with Session() as session:
        run_id = run_llm.run_llm(session, 's3', PROMPT, provider=name, workers=1).id  # everything else by default
        llm_run = load_run(session, run_id).llm_run
        assert (llm_run.model, llm_run.temperature) == (PROVIDERS[name]['default_model'], 0.0)
        assert llm_run.params['provider_config']['backend'] == 'openai'
        raw = session.scalar(select(Batch.raw_response))
        assert raw['choices'][0]['message']['reasoning'] == 'Ich denke nach.'
        assert raw['usage'] == {'prompt_tokens': 700, 'completion_tokens': 300}

    # exactly the request these providers got before there were backends: runs stay comparable
    call = client.calls[0]
    assert set(call) == {'model', 'messages', 'temperature', 'stream', 'stream_options', 'extra_body', 'response_format'}
    assert (call['model'], call['temperature']) == (PROVIDERS[name]['default_model'], 0.0)
    assert call['stream'] is True and call['stream_options'] == {'include_usage': True}
    assert call['extra_body'] == {'chat_template_kwargs': {'enable_thinking': True}}
    assert call['response_format'] == {'type': 'json_object'}
    assert call['messages'][0] == {'role': 'system', 'content': 'Kommentare zum Thema „Elektroautos“.'}
    items = json.loads(call['messages'][1]['content'])
    assert [item['text'] for item in items] == COMMENTS
    assert items[0]['video'] == 'Reichweite & Verbrauch im Test'
    check_database(Session, run_id)
