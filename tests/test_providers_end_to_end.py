# A whole LLM run per kind of provider, as the example config describes it: config -> llm_client
# -> backend -> SDK -> answer -> database. Only the last step is faked: the OpenAI SDK client for
# the Qwen providers, the HTTP connection for Claude (so the real Anthropic SDK builds the request).

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import func, select

from radar.annotation import llm_client, prompts, run_llm
from radar.annotation.backends import create_backend
from radar.annotation.parse import ANSWER_SCHEMA
from radar.annotation.run_llm import load_run, resume_run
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


# --- Claude through the Anthropic SDK ---------------------------------------------------------

def sse(events):
    return ''.join(f'event: {data["type"]}\ndata: {json.dumps(data)}\n\n' for data in events).encode()


def claude_stream(text, model):
    """The server-sent events of one answer: a thinking block, then the text in two pieces."""
    return sse([
        {'type': 'message_start', 'message': {
            'id': 'msg_01', 'type': 'message', 'role': 'assistant', 'content': [], 'model': model,
            'stop_reason': None, 'stop_sequence': None, 'usage': {'input_tokens': 900, 'output_tokens': 1}}},
        {'type': 'content_block_start', 'index': 0,
         'content_block': {'type': 'thinking', 'thinking': '', 'signature': ''}},
        {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'thinking_delta', 'thinking': 'Drei Kommentare.'}},
        {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'signature_delta', 'signature': 'EosnCkYICx'}},
        {'type': 'content_block_stop', 'index': 0},
        {'type': 'content_block_start', 'index': 1, 'content_block': {'type': 'text', 'text': ''}},
        {'type': 'content_block_delta', 'index': 1, 'delta': {'type': 'text_delta', 'text': text[:20]}},
        {'type': 'content_block_delta', 'index': 1, 'delta': {'type': 'text_delta', 'text': text[20:]}},
        {'type': 'content_block_stop', 'index': 1},
        {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn', 'stop_sequence': None},
         'usage': {'output_tokens': 350}},
        {'type': 'message_stop'},
    ])


@pytest.fixture
def claude(monkeypatch):
    """The provider 'anthropic' of the example config with the real SDK on a faked HTTP connection.

    Returns the list of request bodies the SDK sent.
    """
    httpx = pytest.importorskip('httpx2')  # the HTTP library of the Anthropic SDK
    from anthropic import Anthropic
    bodies = []

    def answer(http_request):
        body = json.loads(http_request.content)
        bodies.append(body)
        text = answer_for(body['messages'][0]['content'])
        return httpx.Response(200, headers={'content-type': 'text/event-stream'},
                              content=claude_stream(text, body['model']))

    backend = create_backend(PROVIDERS['anthropic'], 'test-key', timeout=5, max_retries=0)
    backend.client = Anthropic(api_key='test-key', base_url=PROVIDERS['anthropic']['base_url'], max_retries=0,
                               http_client=httpx.Client(transport=httpx.MockTransport(answer)))
    use_example_provider(monkeypatch, 'anthropic', backend)
    return bodies


def test_claude_provider_run(Session, claude):
    with Session() as session:
        run_id = run_llm.run_llm(session, 's3', PROMPT, provider='anthropic', workers=1).id  # everything else by default
        llm_run = load_run(session, run_id).llm_run
        assert llm_run.model == 'claude-sonnet-5-5'
        assert llm_run.temperature == 1.0  # none is sent; this is the value in effect at the API
        assert llm_run.params == {'provider': 'anthropic', 'thinking': True, 'json_mode': True,
                                  'provider_config': llm_client.request_profile('anthropic')}
        assert llm_run.params['provider_config']['request'] == {
            'max_tokens': 64000, 'output_config': {'effort': 'high'}}

        raw = session.scalar(select(Batch.raw_response))  # the message in the shape of the Claude API
        assert [block['type'] for block in raw['content']] == ['thinking', 'text']
        assert raw['content'][0] == {'type': 'thinking', 'thinking': 'Drei Kommentare.'}  # summary kept, signature dropped
        assert (raw['model'], raw['stop_reason']) == ('claude-sonnet-5-5', 'end_turn')
        assert (raw['usage']['input_tokens'], raw['usage']['output_tokens']) == (900, 350)

    body = claude[0]
    assert set(body) == {'model', 'max_tokens', 'stream', 'system', 'messages', 'thinking', 'output_config'}
    assert 'temperature' not in body  # Claude Sonnet 5.5 would answer with an error 400
    assert (body['model'], body['max_tokens'], body['stream']) == ('claude-sonnet-5-5', 64000, True)
    assert body['system'] == 'Kommentare zum Thema „Elektroautos“.'
    assert body['thinking'] == {'type': 'adaptive', 'display': 'summarized'}
    assert body['output_config'] == {'effort': 'high', 'format': {'type': 'json_schema', 'schema': ANSWER_SCHEMA}}
    assert [message['role'] for message in body['messages']] == ['user']
    assert [item['text'] for item in json.loads(body['messages'][0]['content'])] == COMMENTS
    check_database(Session, run_id)


def test_claude_run_with_other_model_and_without_thinking(Session, claude):
    with Session() as session:
        run_id = run_llm.run_llm(session, 's3', PROMPT, provider='anthropic', model='claude-haiku-5-5',
                                 thinking=False, json_mode=False, workers=1).id
        assert load_run(session, run_id).llm_run.model == 'claude-haiku-5-5'
    body = claude[0]
    assert body['model'] == 'claude-haiku-5-5'
    assert body['thinking'] == {'type': 'between_tools'}  # thinking_off of the example config
    assert body['output_config'] == {'effort': 'high'}    # no schema without json_mode
    check_database(Session, run_id)


def test_claude_run_refuses_a_temperature(Session, claude):
    with Session() as session:
        with pytest.raises(ValueError, match="provider 'anthropic' runs at the fixed temperature 1.0"):
            run_llm.run_llm(session, 's3', PROMPT, provider='anthropic', temperature=0.0)
    assert claude == []  # nothing was sent


def test_claude_run_can_be_resumed(Session, claude, monkeypatch):
    with Session() as session:
        run_id = run_llm.start_llm_run(session, 's3', PROMPT, provider='anthropic').id
    with Session() as session:
        resume_run(session, run_id, workers=1)
    assert len(claude) == 1
    check_database(Session, run_id)
