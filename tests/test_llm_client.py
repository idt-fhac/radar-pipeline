# llm_client.py: the rules between the config of a provider and a request, with a fake backend.
# The backends themselves are tested in test_backend_openai.py and test_backend_anthropic.py.

import os

import pytest

from radar.annotation import llm_client
from radar.annotation.backends import BACKENDS, BackendError
from radar.annotation.llm_client import (DEFAULT_PROVIDER, DEFAULT_TEMPERATURE, PROVIDERS, annotate_batch,
                                         check_ready, get_backend, json_mode_style, list_models, parse_json,
                                         provider_config, render_prompt, request_profile, run_settings,
                                         run_temperature, thinking_fields)
from radar.annotation.parse import ANSWER_SCHEMA
from radar.config import EXAMPLE_FILE, load

# Live tests call the real APIs; run them with:  $env:RADAR_LIVE_TESTS = "1"; uv run pytest tests/test_llm_client.py
LIVE = os.getenv('RADAR_LIVE_TESTS') == '1'
live = pytest.mark.skipif(not LIVE, reason='set RADAR_LIVE_TESTS=1 to call the real APIs')

EXAMPLE_PROVIDERS = load(EXAMPLE_FILE)['llm']['providers']  # as in the repository, whatever a local config.toml says


# --- the providers of the config --------------------------------------------------------------

@pytest.mark.parametrize('name', EXAMPLE_PROVIDERS)
def test_every_provider_of_the_example_config_is_complete(name):
    config = EXAMPLE_PROVIDERS[name]
    assert set(llm_client.REQUIRED_KEYS) <= set(config)
    assert set(config) <= set(llm_client.REQUIRED_KEYS + llm_client.OPTIONAL_KEYS)
    assert config['backend'] in BACKENDS
    assert config['base_url'].startswith('https://')


def test_the_example_config_describes_the_three_providers():
    assert set(EXAMPLE_PROVIDERS) == {'idt', 'kiconnect', 'anthropic'}
    assert {name: config['backend'] for name, config in EXAMPLE_PROVIDERS.items()} == {
        'idt': 'openai', 'kiconnect': 'openai', 'anthropic': 'anthropic'}
    # the Qwen providers are sent exactly what they were sent before backends existed
    for name in ['idt', 'kiconnect']:
        assert EXAMPLE_PROVIDERS[name]['json_mode'] == 'json_object'
        assert EXAMPLE_PROVIDERS[name]['thinking_on'] == {'chat_template_kwargs': {'enable_thinking': True}}
        assert EXAMPLE_PROVIDERS[name]['thinking_off'] == {'chat_template_kwargs': {'enable_thinking': False}}
        assert 'fixed_temperature' not in EXAMPLE_PROVIDERS[name] and 'request' not in EXAMPLE_PROVIDERS[name]
    claude = EXAMPLE_PROVIDERS['anthropic']
    assert (claude['json_mode'], claude['fixed_temperature']) == ('json_schema', 1.0)
    assert claude['request']['max_tokens'] > 0  # the Claude API demands it


def test_provider_config_rejects_unknown_incomplete_and_misspelled_entries(add_provider):
    with pytest.raises(ValueError, match="unknown provider 'nope'"):
        provider_config('nope')
    add_provider('incomplete', json_mode=None, base_url=None)
    with pytest.raises(ValueError, match="provider 'incomplete' .* lacks: base_url, json_mode"):
        provider_config('incomplete')
    add_provider('typo', thinking_of={'thinking': False})
    with pytest.raises(ValueError, match="provider 'typo' .* unknown keys: thinking_of"):
        provider_config('typo')


def test_get_backend_needs_the_api_key_and_builds_the_backend_once(add_provider, monkeypatch):
    add_provider('fresh')
    monkeypatch.delitem(llm_client._backends, 'fresh')  # as on first use
    monkeypatch.delenv('TEST_LLM_KEY', raising=False)
    with pytest.raises(RuntimeError, match="TEST_LLM_KEY is not set .* provider 'fresh' needs it"):
        get_backend('fresh')

    monkeypatch.setenv('TEST_LLM_KEY', 'secret')
    backend = get_backend('fresh')
    assert type(backend).__name__ == 'OpenAIBackend'
    assert str(backend.client.base_url).rstrip('/') == 'https://llm.example.org/v1'
    assert backend.client.api_key == 'secret'
    assert get_backend('fresh') is backend  # cached


@pytest.mark.parametrize('name', EXAMPLE_PROVIDERS)
def test_a_backend_can_be_built_for_every_provider_of_the_example_config(name, monkeypatch):
    monkeypatch.setitem(llm_client.PROVIDERS, name, EXAMPLE_PROVIDERS[name])
    monkeypatch.setattr(llm_client, '_backends', {})
    monkeypatch.setenv(EXAMPLE_PROVIDERS[name]['key_env'], 'test-key')
    backend = get_backend(name)  # no request is sent
    assert str(backend.client.base_url).rstrip('/') == EXAMPLE_PROVIDERS[name]['base_url']


def test_unknown_backend_is_refused(add_provider, monkeypatch):
    add_provider('other', backend='gemini')
    monkeypatch.delitem(llm_client._backends, 'other')
    monkeypatch.setenv('TEST_LLM_KEY', 'secret')
    with pytest.raises(ValueError, match="unknown backend 'gemini', known: openai, anthropic"):
        get_backend('other')


def test_list_models_is_sorted(add_provider):
    add_provider('test')
    assert list_models('test') == ['model-a', 'model-b']


# --- temperature ------------------------------------------------------------------------------

def test_temperature_defaults_to_the_config_and_can_be_set(add_provider):
    add_provider('free')
    assert run_temperature('free') == DEFAULT_TEMPERATURE
    assert run_temperature('free', 0.7) == 0.7
    assert run_temperature('free', 0.0) == 0.0


def test_fixed_temperature_is_the_only_one_a_provider_runs_at(add_provider):
    add_provider('fixed', fixed_temperature=1.0)
    assert run_temperature('fixed') == 1.0
    assert run_temperature('fixed', 1.0) == 1.0  # asking for the value in effect is fine
    with pytest.raises(ValueError, match="provider 'fixed' runs at the fixed temperature 1.0"):
        run_temperature('fixed', 0.0)


def test_temperature_is_sent_unless_it_is_fixed(add_provider):
    free, fixed = add_provider('free'), add_provider('fixed', fixed_temperature=1.0)
    annotate_batch('system', [], provider='free')
    annotate_batch('system', [], provider='free', temperature=0.3)
    annotate_batch('system', [], provider='fixed')
    annotate_batch('system', [], provider='fixed', temperature=1.0)
    assert [request['temperature'] for request in free.requests] == [DEFAULT_TEMPERATURE, 0.3]
    assert [request['temperature'] for request in fixed.requests] == [None, None]
    with pytest.raises(ValueError, match='fixed temperature'):
        annotate_batch('system', [], provider='fixed', temperature=0.2)


# --- the reasoning switch ---------------------------------------------------------------------

ON, OFF = {'thinking': {'type': 'adaptive'}}, {'thinking': {'type': 'disabled'}}


def test_thinking_fields_come_from_the_config(add_provider):
    add_provider('both', thinking_on=ON, thinking_off=OFF)
    assert thinking_fields('both', True) == ON
    assert thinking_fields('both', False) == OFF
    assert thinking_fields('both', None) == {}  # nothing is sent, the provider's default applies


def test_a_provider_without_the_switch_refuses_it(add_provider):
    add_provider('always-on', thinking_on=ON)
    assert thinking_fields('always-on', True) == ON
    with pytest.raises(ValueError, match="provider 'always-on' cannot switch the reasoning phase off: .* thinking_off"):
        thinking_fields('always-on', False)
    add_provider('plain')
    with pytest.raises(ValueError, match="cannot switch the reasoning phase on: .* thinking_on"):
        thinking_fields('plain', True)
    assert thinking_fields('plain', None) == {}


def test_request_fields_are_the_fixed_ones_merged_with_the_switch(add_provider):
    backend = add_provider('test', request={'max_tokens': 100, 'output_config': {'effort': 'high'}},
                       thinking_on={'thinking': {'type': 'adaptive'}, 'output_config': {'verbose': True}},
                       thinking_off=OFF)
    for thinking in [True, False, None]:
        annotate_batch('system', [], provider='test', thinking=thinking)
    assert [request['fields'] for request in backend.requests] == [
        {'max_tokens': 100, 'output_config': {'effort': 'high', 'verbose': True}, 'thinking': {'type': 'adaptive'}},
        {'max_tokens': 100, 'output_config': {'effort': 'high'}, 'thinking': {'type': 'disabled'}},
        {'max_tokens': 100, 'output_config': {'effort': 'high'}},
    ]
    # the config itself is not changed by merging
    assert llm_client.PROVIDERS['test']['request'] == {'max_tokens': 100, 'output_config': {'effort': 'high'}}


# --- JSON mode --------------------------------------------------------------------------------

@pytest.mark.parametrize('style', ['json_object', 'json_schema'])
def test_json_mode_is_enforced_the_way_the_provider_says(add_provider, style):
    backend = add_provider('test', json_mode=style)
    assert json_mode_style('test', True) == style
    assert json_mode_style('test', False) is None
    annotate_batch('system', [], provider='test', json_mode=True)
    annotate_batch('system', [], provider='test', json_mode=False)
    assert [request['json_mode'] for request in backend.requests] == [style, None]
    assert backend.requests[0]['schema'] is ANSWER_SCHEMA


def test_a_provider_without_json_mode_refuses_it(add_provider):
    add_provider('plain', json_mode='none')
    assert json_mode_style('plain', False) is None
    with pytest.raises(ValueError, match="provider 'plain' cannot enforce JSON answers"):
        json_mode_style('plain', True)


# --- what a run stores and checks -------------------------------------------------------------

def test_request_profile_is_what_shapes_a_request(add_provider):
    add_provider('test', fixed_temperature=1.0, request={'max_tokens': 100}, thinking_on=ON)
    assert request_profile('test') == {
        'backend': 'openai', 'base_url': 'https://llm.example.org/v1', 'json_mode': 'json_object',
        'fixed_temperature': 1.0, 'request': {'max_tokens': 100}, 'thinking_on': ON}
    # neither the name of the key variable nor the default model: a run stores its own model


def test_run_settings_resolves_model_and_temperature(add_provider):
    add_provider('test', fixed_temperature=1.0, thinking_on=ON)
    assert run_settings('test', thinking=True, json_mode=True) == {
        'model': 'default-model', 'temperature': 1.0, 'profile': request_profile('test')}
    assert run_settings('test', model='other-model')['model'] == 'other-model'


@pytest.mark.parametrize('settings, message', [
    ({'temperature': 0.0}, 'fixed temperature'),
    ({'thinking': False}, 'cannot switch the reasoning phase off'),
    ({'json_mode': True}, 'cannot enforce JSON answers'),
])
def test_run_settings_refuses_what_the_provider_cannot_do(add_provider, settings, message):
    add_provider('test', fixed_temperature=1.0, thinking_on=ON, json_mode='none')
    with pytest.raises(ValueError, match=message):
        run_settings('test', **settings)


def test_run_settings_needs_the_api_key(add_provider, monkeypatch):
    add_provider('test')
    monkeypatch.delitem(llm_client._backends, 'test')
    monkeypatch.delenv('TEST_LLM_KEY', raising=False)
    with pytest.raises(RuntimeError, match='TEST_LLM_KEY is not set'):
        run_settings('test')


def test_check_ready_compares_the_stored_profile_with_the_config(add_provider, monkeypatch):
    add_provider('test', request={'max_tokens': 100}, thinking_on=ON)
    stored = request_profile('test')
    check_ready('test', stored)
    check_ready('test')  # older runs stored no profile

    monkeypatch.setitem(llm_client.PROVIDERS['test'], 'default_model', 'newer-model')  # does not matter
    check_ready('test', stored)
    monkeypatch.setitem(llm_client.PROVIDERS['test'], 'request', {'max_tokens': 200})
    monkeypatch.setitem(llm_client.PROVIDERS['test'], 'base_url', 'https://other.example.org')
    monkeypatch.delitem(llm_client.PROVIDERS['test'], 'thinking_on')
    with pytest.raises(ValueError, match=r"provider 'test' has changed since this run started "
                                         r"\(base_url, request, thinking_on\)"):
        check_ready('test', stored)


# --- prompt and parsing -----------------------------------------------------------------------

def test_render_prompt_keeps_json_braces():
    assert render_prompt('Thema „{THEMA}“ {"id": 1}', 'E-Auto') == 'Thema „E-Auto“ {"id": 1}'


@pytest.mark.parametrize('content', [
    '{"ergebnisse": []}',
    '```json\n{"ergebnisse": []}\n```',
    '  ```\n{"ergebnisse": []}\n```  ',
])
def test_parse_json_accepts_plain_and_fenced(content):
    assert parse_json(content) == {'ergebnisse': []}


@pytest.mark.parametrize('content', ['', 'Hier ist das Ergebnis: {', '[1, 2]'])
def test_parse_json_rejects_invalid(content):
    with pytest.raises(ValueError):
        parse_json(content)


# --- annotate_batch ---------------------------------------------------------------------------

def test_annotate_batch_builds_the_request_and_returns_the_answer(add_provider):
    backend = add_provider('test')
    result = annotate_batch('system prompt', [{'id': 1, 'text': 'Reichweite ätzend'}], provider='test')
    request = backend.requests[0]
    assert (request['model'], request['system']) == ('default-model', 'system prompt')
    assert request['user'] == '[{"id": 1, "text": "Reichweite ätzend"}]'  # umlauts not escaped
    assert result == {'model': 'reported-model', 'raw': {'the': 'raw answer'}, 'content': '{"ergebnisse": []}',
                      'parsed': {'ergebnisse': []}, 'error': None}


def test_annotate_batch_explicit_model(add_provider):
    backend = add_provider('test')
    annotate_batch('system', [], provider='test', model='other-model')
    assert backend.requests[0]['model'] == 'other-model'


def test_annotate_batch_failed_request_does_not_raise(add_provider):
    add_provider('test', error=BackendError('APIConnectionError: Connection error.'))
    result = annotate_batch('system', [{'id': 1, 'text': 'x'}], provider='test')
    assert result == {'model': None, 'raw': None, 'content': None, 'parsed': None,
                      'error': 'APIConnectionError: Connection error.'}


def test_annotate_batch_invalid_json_keeps_raw_and_names_the_stop_reason(add_provider):
    add_provider('test', content='{"ergebnisse": [{"id": 1, "posi', stop='max_tokens')
    result = annotate_batch('system', [{'id': 1, 'text': 'x'}], provider='test')
    assert result['raw'] is not None and result['parsed'] is None
    assert result['content'] == '{"ergebnisse": [{"id": 1, "posi'
    assert result['error'].startswith("invalid JSON (model stopped with 'max_tokens')")


def test_annotate_batch_other_errors_are_not_swallowed(add_provider):
    # only failures of the API are recorded as a failed batch; a bug must stay visible
    add_provider('test', error=KeyError('bug'))
    with pytest.raises(KeyError):
        annotate_batch('system', [], provider='test')


# --- live: the real APIs ----------------------------------------------------------------------

@pytest.fixture
def real(request, monkeypatch):
    """Real backends instead of the stand-ins of conftest.py; skips a provider whose key is missing."""
    name = request.node.callspec.params['name']
    if not os.getenv(PROVIDERS[name]['key_env']):
        pytest.skip(f'{PROVIDERS[name]["key_env"]} is not set')
    monkeypatch.setattr(llm_client, '_backends', {})


@live
@pytest.mark.parametrize('name', PROVIDERS)
def test_live_default_model_is_offered(name, real):
    assert PROVIDERS[name]['default_model'] in list_models(name)


@live
@pytest.mark.parametrize('name', PROVIDERS)
def test_live_annotate_batch(name, real):
    result = annotate_batch('Antworte ausschließlich mit {"ergebnisse": []}.',
                            [{'id': 1, 'text': 'Test'}], provider=name, thinking=True, json_mode=True)
    assert result['error'] is None, result['error']
    assert result['model']  # reported name may differ from the requested alias (KI:connect)
    assert isinstance(result['parsed'].get('ergebnisse'), list)


@live
@pytest.mark.parametrize('name', PROVIDERS)
def test_live_thinking_can_be_switched_off(name, real):
    if 'thinking_off' not in PROVIDERS[name]:
        pytest.skip(f'provider {name!r} cannot switch thinking off')
    result = annotate_batch('Antworte ausschließlich mit {"ergebnisse": []}.',
                            [{'id': 1, 'text': 'Test'}], provider=name, thinking=False)
    assert result['error'] is None, result['error']
    raw = result['raw']
    if PROVIDERS[name]['backend'] == 'anthropic':  # an answer is a list of blocks
        assert [block['type'] for block in raw['content']] == ['text']
    else:
        details = raw['usage'].get('completion_tokens_details') or {}
        assert not details.get('reasoning_tokens'), f'{details.get("reasoning_tokens")} reasoning tokens'


def test_default_provider_exists():
    assert DEFAULT_PROVIDER in PROVIDERS
