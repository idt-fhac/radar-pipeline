# The OpenAI-compatible backend with a fake SDK client: what is sent and how the stream is joined.

from types import SimpleNamespace

import pytest
from openai import APIConnectionError

from radar.annotation.backends import BackendError, create_backend
from radar.annotation.backends.openai_chat import OpenAIBackend, collect_stream

CONFIG = {'backend': 'openai', 'base_url': 'https://llm.example.org/v1', 'key_env': 'TEST_LLM_KEY',
          'default_model': 'default-model', 'json_mode': 'json_object'}
SCHEMA = {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}


class FakeClient:
    """Stands in for the OpenAI client: streams a fixed answer in chunks or raises a fixed error."""

    def __init__(self, content=None, error=None, model='fake-model', reasoning='Ich denke nach. ', chunk_size=7):
        self.content, self.error, self.model = content, error, model
        self.reasoning, self.chunk_size = reasoning, chunk_size
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.models = SimpleNamespace(list=self.list_models)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.chunks()

    def chunks(self):
        def chunk(content=None, reasoning=None, finish_reason=None, usage=None):
            delta = SimpleNamespace(content=content, reasoning=reasoning)
            choices = [] if usage else [SimpleNamespace(delta=delta, finish_reason=finish_reason)]
            return SimpleNamespace(model=self.model, choices=choices, usage=usage)
        yield chunk(reasoning=self.reasoning)
        text = self.content or ''
        for start in range(0, len(text), self.chunk_size):
            yield chunk(content=text[start:start + self.chunk_size])
        yield chunk(finish_reason='stop')
        usage = SimpleNamespace(model_dump=lambda mode: {'completion_tokens': 42})
        yield chunk(usage=usage)

    def list_models(self):
        if self.error is not None:
            raise self.error
        return [SimpleNamespace(id='model-b'), SimpleNamespace(id='model-a')]


def connection_error():
    # built without __init__: its signature differs between openai versions (request is required in newer ones)
    error = APIConnectionError.__new__(APIConnectionError)
    Exception.__init__(error, 'Connection error.')
    return error


def backend_with(client, **config):
    """An OpenAIBackend whose SDK client is replaced by the fake."""
    backend = OpenAIBackend({**CONFIG, **config}, 'test-key', timeout=5, max_retries=0)
    backend.client = client
    return backend


def request(**changes):
    return {'model': 'some-model', 'system': 'system prompt', 'user': '[{"id": 1}]', 'temperature': 0.0,
            'fields': {}, 'json_mode': None, 'schema': SCHEMA, **changes}


# --- setting up -------------------------------------------------------------------------------

def test_backend_connects_to_the_base_url_with_the_settings_given():
    backend = create_backend(CONFIG, 'secret', timeout=600, max_retries=3)  # no request is sent
    assert isinstance(backend, OpenAIBackend)
    assert str(backend.client.base_url).rstrip('/') == 'https://llm.example.org/v1'
    assert (backend.client.api_key, backend.client.max_retries) == ('secret', 3)
    assert backend.client.timeout == 600


@pytest.mark.parametrize('json_mode', ['json_object', 'json_schema', 'none'])
def test_backend_knows_its_json_modes(json_mode):
    OpenAIBackend({**CONFIG, 'json_mode': json_mode}, 'test-key', 5, 0)


def test_backend_refuses_an_unknown_json_mode():
    with pytest.raises(ValueError, match="json_mode = 'yaml', use one of: json_object, json_schema, none"):
        OpenAIBackend({**CONFIG, 'json_mode': 'yaml'}, 'test-key', 5, 0)


# --- the request ------------------------------------------------------------------------------

def test_request_is_a_streamed_chat_completion_with_system_and_user_message():
    client = FakeClient(content='{"ergebnisse": []}')
    backend_with(client).complete(request())
    call = client.calls[0]
    assert call['model'] == 'some-model'
    assert call['messages'] == [{'role': 'system', 'content': 'system prompt'},
                                {'role': 'user', 'content': '[{"id": 1}]'}]
    assert call['stream'] is True and call['stream_options'] == {'include_usage': True}
    assert call['temperature'] == 0.0
    assert call['extra_body'] == {} and 'response_format' not in call


def test_temperature_is_left_out_if_none():
    client = FakeClient(content='{}')
    backend_with(client).complete(request(temperature=None))
    backend_with(client).complete(request(temperature=0.7))
    assert 'temperature' not in client.calls[0]
    assert client.calls[1]['temperature'] == 0.7


def test_extra_fields_go_into_the_request_body():
    client = FakeClient(content='{}')
    fields = {'chat_template_kwargs': {'enable_thinking': False}, 'top_k': 20}
    backend_with(client).complete(request(fields=fields))
    assert client.calls[0]['extra_body'] == fields


@pytest.mark.parametrize('json_mode, expected', [
    ('json_object', {'type': 'json_object'}),
    ('json_schema', {'type': 'json_schema', 'json_schema': {'name': 'answer', 'strict': True, 'schema': SCHEMA}}),
    (None, None),
])
def test_json_mode_becomes_the_response_format(json_mode, expected):
    client = FakeClient(content='{}')
    backend_with(client).complete(request(json_mode=json_mode))
    assert client.calls[0].get('response_format') == expected


# --- the answer -------------------------------------------------------------------------------

def test_answer_joins_the_stream():
    content = '{"ergebnisse": [{"id": 1, "position": "dafuer", "kriterien": []}]}'
    answer = backend_with(FakeClient(content=content)).complete(request())
    assert (answer['model'], answer['content'], answer['stop']) == ('fake-model', content, 'stop')
    raw = answer['raw']
    assert raw['model'] == 'fake-model' and raw['stream'] is True
    assert raw['usage'] == {'completion_tokens': 42}
    assert raw['choices'] == [{'index': 0, 'finish_reason': 'stop', 'message': {
        'role': 'assistant', 'content': content, 'reasoning': 'Ich denke nach. '}}]


def test_collect_stream_without_reasoning_and_usage():
    def chunk(content, finish_reason=None):
        delta = SimpleNamespace(content=content)  # a provider without reasoning has no such attribute
        return SimpleNamespace(model='m', usage=None, choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])
    raw = collect_stream([chunk('Hal'), chunk('lo'), chunk(None, 'length')])
    assert raw['choices'][0] == {'index': 0, 'finish_reason': 'length',
                                 'message': {'role': 'assistant', 'content': 'Hallo', 'reasoning': None}}
    assert raw['usage'] is None


def test_collect_stream_reads_reasoning_under_both_names():
    def chunk(**delta):
        return SimpleNamespace(model='m', usage=None,
                               choices=[SimpleNamespace(delta=SimpleNamespace(content=None, **delta), finish_reason=None)])
    raw = collect_stream([chunk(reasoning='a'), chunk(reasoning_content='b')])
    assert raw['choices'][0]['message']['reasoning'] == 'ab'


# --- errors -----------------------------------------------------------------------------------

def test_sdk_errors_become_backend_errors():
    backend = backend_with(FakeClient(error=connection_error()))
    with pytest.raises(BackendError, match='APIConnectionError: Connection error.'):
        backend.complete(request())
    with pytest.raises(BackendError, match='APIConnectionError'):
        backend.list_models()


def test_error_while_streaming_becomes_a_backend_error():
    class Breaking(FakeClient):
        def chunks(self):
            yield from ()
            raise connection_error()
    with pytest.raises(BackendError):
        backend_with(Breaking()).complete(request())


def test_list_models_returns_the_ids():
    assert backend_with(FakeClient()).list_models() == ['model-b', 'model-a']
