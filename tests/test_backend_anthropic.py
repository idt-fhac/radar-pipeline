# The Claude backend with a fake SDK client: what is sent and what is read from the answer.

import json
from types import SimpleNamespace

import pytest
from anthropic import Anthropic, APIConnectionError

from radar.annotation.backends import BackendError, create_backend
from radar.annotation.backends.anthropic_messages import AnthropicBackend
from radar.annotation.parse import ANSWER_SCHEMA

CONFIG = {'backend': 'anthropic', 'base_url': 'https://api.anthropic.com', 'key_env': 'TEST_LLM_KEY',
          'default_model': 'claude-sonnet-5-5', 'json_mode': 'json_schema',
          'request': {'max_tokens': 64000, 'output_config': {'effort': 'high'}}}
ANSWER = '{"ergebnisse": [{"id": 1, "position": "dafuer", "kriterien": []}]}'


def message(content=None, stop_reason='end_turn'):
    """A final message as the API returns it, as a dict."""
    if content is None:
        content = [{'type': 'thinking', 'thinking': 'Kurze Zusammenfassung.', 'signature': 'EosnCkYICx' * 50},
                   {'type': 'text', 'text': ANSWER}]
    return {'id': 'msg_01', 'type': 'message', 'role': 'assistant', 'model': 'claude-sonnet-5-5',
            'content': content, 'stop_reason': stop_reason,
            'usage': {'input_tokens': 900, 'output_tokens': 350}}


class FakeStream:
    """What client.messages.stream(...) returns: a context manager with get_final_message()."""

    def __init__(self, final, error):
        self.final, self.error = final, error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        if self.error is not None:
            raise self.error
        return SimpleNamespace(model_dump=lambda mode: self.final)


class FakeClient:
    """Stands in for the Anthropic client: records the calls, answers with a fixed message or error."""

    def __init__(self, final=None, error=None, error_on_open=None):
        self.final, self.error, self.error_on_open = final or message(), error, error_on_open
        self.calls = []
        self.messages = SimpleNamespace(stream=self.stream)
        self.models = SimpleNamespace(list=self.list_models)

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.error_on_open is not None:
            raise self.error_on_open
        return FakeStream(self.final, self.error)

    def list_models(self):
        if self.error is not None:
            raise self.error
        return [SimpleNamespace(id='claude-sonnet-5-5'), SimpleNamespace(id='claude-haiku-5-5')]


def connection_error():
    error = APIConnectionError.__new__(APIConnectionError)  # see test_backend_openai.py
    Exception.__init__(error, 'Connection error.')
    return error


def backend_with(client, **config):
    backend = AnthropicBackend({**CONFIG, **config}, 'test-key', timeout=5, max_retries=0)
    backend.client = client
    return backend


def request(**changes):
    return {'model': 'claude-sonnet-5-5', 'system': 'system prompt', 'user': '[{"id": 1}]', 'temperature': None,
            'fields': {'max_tokens': 64000, 'output_config': {'effort': 'high'},
                       'thinking': {'type': 'adaptive', 'display': 'summarized'}},
            'json_mode': 'json_schema', 'schema': ANSWER_SCHEMA, **changes}


# --- setting up -------------------------------------------------------------------------------

def test_backend_connects_to_the_base_url_with_the_settings_given():
    backend = create_backend(CONFIG, 'secret', timeout=600, max_retries=3)  # no request is sent
    assert isinstance(backend, AnthropicBackend)
    assert str(backend.client.base_url).rstrip('/') == 'https://api.anthropic.com'
    assert (backend.client.api_key, backend.client.max_retries) == ('secret', 3)
    assert backend.client.timeout == 600


def test_backend_needs_max_tokens_in_the_config():
    for broken in [{'request': {'output_config': {'effort': 'high'}}}, {'request': None}]:
        config = {key: value for key, value in {**CONFIG, **broken}.items() if value is not None}
        with pytest.raises(ValueError, match='needs request = { max_tokens'):
            AnthropicBackend(config, 'test-key', 5, 0)


def test_backend_enforces_json_only_with_a_schema():
    AnthropicBackend({**CONFIG, 'json_mode': 'none'}, 'test-key', 5, 0)
    with pytest.raises(ValueError, match="json_mode = 'json_object', use one of: json_schema, none"):
        AnthropicBackend({**CONFIG, 'json_mode': 'json_object'}, 'test-key', 5, 0)


# --- the request ------------------------------------------------------------------------------

def test_request_is_a_streamed_message_with_system_prompt_and_one_user_message():
    client = FakeClient()
    backend_with(client).complete(request())
    call = client.calls[0]
    assert (call['model'], call['max_tokens'], call['system']) == ('claude-sonnet-5-5', 64000, 'system prompt')
    assert call['messages'] == [{'role': 'user', 'content': '[{"id": 1}]'}]
    assert 'temperature' not in call and 'temperature' not in call['extra_body']  # Sonnet 5.5 rejects it


def test_other_fields_go_into_the_request_body_with_the_schema_next_to_the_effort():
    client = FakeClient()
    backend_with(client).complete(request())
    assert client.calls[0]['extra_body'] == {
        'thinking': {'type': 'adaptive', 'display': 'summarized'},
        'output_config': {'effort': 'high', 'format': {'type': 'json_schema', 'schema': ANSWER_SCHEMA}},
    }


def test_without_json_mode_no_schema_is_sent():
    client = FakeClient()
    backend_with(client).complete(request(json_mode=None))
    assert client.calls[0]['extra_body']['output_config'] == {'effort': 'high'}


def test_request_fields_are_not_changed():
    fields = {'max_tokens': 1000, 'output_config': {'effort': 'low'}}
    backend_with(FakeClient()).complete(request(fields=fields))
    assert fields == {'max_tokens': 1000, 'output_config': {'effort': 'low'}}  # reused for every batch


def test_temperature_is_sent_if_given():
    client = FakeClient()  # an entry for an older model that accepts a temperature
    backend_with(client).complete(request(temperature=0.0))
    assert client.calls[0]['extra_body']['temperature'] == 0.0  # in the body: the SDK has no such parameter


# --- the answer -------------------------------------------------------------------------------

def test_answer_is_the_text_and_the_raw_message_without_signatures():
    answer = backend_with(FakeClient()).complete(request())
    assert (answer['model'], answer['content'], answer['stop']) == ('claude-sonnet-5-5', ANSWER, 'end_turn')
    raw = answer['raw']
    assert raw['content'] == [{'type': 'thinking', 'thinking': 'Kurze Zusammenfassung.'},  # the summary stays
                              {'type': 'text', 'text': ANSWER}]
    assert raw['usage'] == {'input_tokens': 900, 'output_tokens': 350}
    assert raw['stop_reason'] == 'end_turn'


def test_text_blocks_are_joined_and_other_blocks_ignored():
    content = [{'type': 'text', 'text': '{"ergeb'}, {'type': 'thinking', 'thinking': '', 'signature': 'x'},
               {'type': 'text', 'text': 'nisse": []}'}]
    answer = backend_with(FakeClient(final=message(content))).complete(request())
    assert answer['content'] == '{"ergebnisse": []}'


def test_answer_cut_off_at_max_tokens_reports_the_stop_reason():
    final = message([{'type': 'text', 'text': '{"ergebnisse": [{"id": 1, "posi'}], stop_reason='max_tokens')
    answer = backend_with(FakeClient(final=final)).complete(request())
    assert (answer['content'], answer['stop']) == ('{"ergebnisse": [{"id": 1, "posi', 'max_tokens')


def test_answer_without_text_is_an_empty_string():
    answer = backend_with(FakeClient(final=message([], stop_reason='refusal'))).complete(request())
    assert (answer['content'], answer['stop']) == ('', 'refusal')


# --- errors -----------------------------------------------------------------------------------

def test_sdk_errors_become_backend_errors():
    for client in [FakeClient(error=connection_error()), FakeClient(error_on_open=connection_error())]:
        with pytest.raises(BackendError, match='APIConnectionError: Connection error.'):
            backend_with(client).complete(request())
    with pytest.raises(BackendError, match='APIConnectionError'):
        backend_with(FakeClient(error=connection_error())).list_models()


def test_list_models_returns_the_ids():
    assert backend_with(FakeClient()).list_models() == ['claude-sonnet-5-5', 'claude-haiku-5-5']


# --- through the real SDK, with a faked HTTP connection ---------------------------------------
# The tests above trust that the SDK is called correctly. This one lets the SDK build the HTTP
# request and read a stream of server-sent events, as the API documentation shows them.

def sse(events):
    return ''.join(f'event: {data["type"]}\ndata: {json.dumps(data)}\n\n' for data in events).encode()


STREAM = sse([
    {'type': 'message_start', 'message': {
        'id': 'msg_01', 'type': 'message', 'role': 'assistant', 'content': [], 'model': 'claude-sonnet-5-5',
        'stop_reason': None, 'stop_sequence': None, 'usage': {'input_tokens': 900, 'output_tokens': 1}}},
    {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'thinking', 'thinking': '', 'signature': ''}},
    {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'thinking_delta', 'thinking': 'Kurze '}},
    {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'thinking_delta', 'thinking': 'Zusammenfassung.'}},
    {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'signature_delta', 'signature': 'EosnCkYICx'}},
    {'type': 'content_block_stop', 'index': 0},
    {'type': 'content_block_start', 'index': 1, 'content_block': {'type': 'text', 'text': ''}},
    {'type': 'content_block_delta', 'index': 1, 'delta': {'type': 'text_delta', 'text': '{"ergebnisse": '}},
    {'type': 'content_block_delta', 'index': 1, 'delta': {'type': 'text_delta', 'text': '[]}'}},
    {'type': 'content_block_stop', 'index': 1},
    {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn', 'stop_sequence': None},
     'usage': {'output_tokens': 350}},
    {'type': 'message_stop'},
])


def test_the_sdk_sends_the_request_and_reads_the_stream_as_expected():
    httpx = pytest.importorskip('httpx2')  # the HTTP library of the SDK
    sent = {}

    def answer_with_stream(http_request):
        sent['url'] = str(http_request.url)
        sent['body'] = json.loads(http_request.content)
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=STREAM)

    backend = AnthropicBackend(CONFIG, 'test-key', timeout=5, max_retries=0)
    backend.client = Anthropic(api_key='test-key', base_url=CONFIG['base_url'], max_retries=0,
                               http_client=httpx.Client(transport=httpx.MockTransport(answer_with_stream)))
    answer = backend.complete(request())

    assert sent['url'] == 'https://api.anthropic.com/v1/messages'
    assert sent['body'] == {
        'model': 'claude-sonnet-5-5',
        'max_tokens': 64000,
        'stream': True,
        'system': 'system prompt',
        'messages': [{'role': 'user', 'content': '[{"id": 1}]'}],
        'thinking': {'type': 'adaptive', 'display': 'summarized'},
        'output_config': {'effort': 'high', 'format': {'type': 'json_schema', 'schema': ANSWER_SCHEMA}},
    }  # no temperature

    assert (answer['model'], answer['content'], answer['stop']) == ('claude-sonnet-5-5', '{"ergebnisse": []}', 'end_turn')
    blocks = answer['raw']['content']
    assert [block['type'] for block in blocks] == ['thinking', 'text']
    assert blocks[0]['thinking'] == 'Kurze Zusammenfassung.' and 'signature' not in blocks[0]
    assert (answer['raw']['usage']['input_tokens'], answer['raw']['usage']['output_tokens']) == (900, 350)
    json.dumps(answer['raw'])  # can be stored as batch.raw_response


def test_an_error_status_of_the_api_becomes_a_backend_error():
    httpx = pytest.importorskip('httpx2')
    body = {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'temperature is not supported'}}
    transport = httpx.MockTransport(lambda http_request: httpx.Response(400, json=body))
    backend = AnthropicBackend(CONFIG, 'test-key', timeout=5, max_retries=0)
    backend.client = Anthropic(api_key='test-key', base_url=CONFIG['base_url'], max_retries=0,
                               http_client=httpx.Client(transport=transport))
    with pytest.raises(BackendError, match='BadRequestError.*temperature is not supported'):
        backend.complete(request(temperature=0.0))


def test_a_connection_lost_while_the_answer_streams_becomes_a_backend_error():
    # Seen on 02.12.: the computer went into standby during a batch. The SDK passes such an error
    # on as it comes from its HTTP library, not as one of its own errors, and the run crashed.
    httpx = pytest.importorskip('httpx2')

    class BreaksMidway(httpx.SyncByteStream):
        def __iter__(self):
            yield STREAM[:len(STREAM) // 2]
            raise httpx.ReadError('connection lost')

    transport = httpx.MockTransport(lambda http_request: httpx.Response(
        200, headers={'content-type': 'text/event-stream'}, stream=BreaksMidway()))
    backend = AnthropicBackend(CONFIG, 'test-key', timeout=5, max_retries=0)
    backend.client = Anthropic(api_key='test-key', base_url=CONFIG['base_url'], max_retries=0,
                               http_client=httpx.Client(transport=transport))
    with pytest.raises(BackendError, match='ReadError: connection lost'):
        backend.complete(request())


def test_a_lost_connection_is_recorded_as_a_failed_batch(add_provider, monkeypatch):
    # what the run needs: annotate_batch returns the error instead of raising, so the batch is resent
    httpx = pytest.importorskip('httpx2')
    from radar.annotation import llm_client

    class BreaksAtOnce(httpx.SyncByteStream):
        def __iter__(self):
            raise httpx.RemoteProtocolError('peer closed connection without sending complete message body')
            yield b''

    transport = httpx.MockTransport(lambda http_request: httpx.Response(
        200, headers={'content-type': 'text/event-stream'}, stream=BreaksAtOnce()))
    backend = AnthropicBackend(CONFIG, 'test-key', timeout=5, max_retries=0)
    backend.client = Anthropic(api_key='test-key', base_url=CONFIG['base_url'], max_retries=0,
                               http_client=httpx.Client(transport=transport))
    add_provider('claude', **{key: CONFIG[key] for key in ['backend', 'base_url', 'json_mode', 'request']})
    monkeypatch.setitem(llm_client._backends, 'claude', backend)

    result = llm_client.annotate_batch('system', [{'id': 1, 'text': 'x'}], provider='claude')
    assert result['raw'] is None and result['parsed'] is None
    assert result['error'].startswith('RemoteProtocolError: peer closed connection')


def test_a_temperature_reaches_the_request_body_through_the_real_sdk():
    httpx = pytest.importorskip('httpx2')
    sent = {}

    def answer_with_stream(http_request):
        sent['body'] = json.loads(http_request.content)
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=STREAM)

    backend = AnthropicBackend(CONFIG, 'test-key', timeout=5, max_retries=0)
    backend.client = Anthropic(api_key='test-key', base_url=CONFIG['base_url'], max_retries=0,
                               http_client=httpx.Client(transport=httpx.MockTransport(answer_with_stream)))
    backend.complete(request(temperature=0.5))
    assert sent['body']['temperature'] == 0.5
