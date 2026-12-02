# llm_client.py — the pipeline's one door to the LLMs.
# Knows no database and no SDK: it reads the providers from the config, checks what a provider
# can do and hands plain requests to the provider's backend (see backends/).

import json
import logging
import os
import re

from radar.annotation.backends import NO_JSON_MODE, BackendError, create_backend
from radar.annotation.parse import ANSWER_SCHEMA
from radar.config import SOURCE, merge, providers, setting

logger = logging.getLogger(__name__)

# Providers come from the [llm] section of config.toml / config.example.toml, where every key
# of an entry is explained.
PROVIDERS, DEFAULT_PROVIDER = providers('llm')
DEFAULT_TEMPERATURE = setting('llm', 'temperature')
TIMEOUT = setting('llm', 'timeout')
MAX_RETRIES = setting('llm', 'max_retries')

REQUIRED_KEYS = ['backend', 'base_url', 'key_env', 'default_model', 'json_mode']
OPTIONAL_KEYS = ['fixed_temperature', 'request', 'thinking_on', 'thinking_off']
# The keys that decide what a request looks like. A run stores them (llm_run.params) and can
# only be resumed while they are unchanged. Not part of it: the name of the key variable and
# the default model (a run stores its own model).
PROFILE_KEYS = ['backend', 'base_url', 'json_mode', 'fixed_temperature', 'request', 'thinking_on', 'thinking_off']

# just in the case of the model wrapping the JSON
CODE_FENCE = re.compile(r'^```(?:json)?\s*(.*?)\s*```$', re.DOTALL)

_backends = {}  # one backend per provider, created on first use (keeps the HTTP connection open)


# --- providers: what the config says and what follows from it -----------------------------

def provider_config(provider):
    """The provider's entry in the config, checked for missing and misspelled keys."""
    if provider not in PROVIDERS:
        raise ValueError(f'unknown provider {provider!r}, known: {", ".join(PROVIDERS)}')
    config = PROVIDERS[provider]
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f'provider {provider!r} in {SOURCE} lacks: {", ".join(missing)}')
    unknown = [key for key in config if key not in REQUIRED_KEYS + OPTIONAL_KEYS]
    if unknown:  # a misspelled optional key would otherwise be ignored silently
        raise ValueError(f'provider {provider!r} in {SOURCE} has unknown keys: {", ".join(unknown)}')
    return config


def get_backend(provider):
    """The backend of a provider; needs the provider's API key in the environment."""
    if provider not in _backends:
        config = provider_config(provider)
        api_key = os.getenv(config['key_env'])
        if not api_key:
            raise RuntimeError(f'{config["key_env"]} is not set (expected in .env); provider {provider!r} needs it')
        _backends[provider] = create_backend(config, api_key, TIMEOUT, MAX_RETRIES)
    return _backends[provider]


def request_profile(provider):
    """Everything in the provider's config that shapes a request, to be stored with a run."""
    config = provider_config(provider)
    return {key: config[key] for key in PROFILE_KEYS if key in config}


def run_temperature(provider, temperature=None):
    """The temperature a run has at this provider.

    A provider with fixed_temperature accepts no temperature in the request (Claude 4.7 and
    later): its runs have that value, and asking for another one is an error instead of a
    value in the database that was never in effect.
    :param temperature: the value asked for; None means the default
    """
    config = provider_config(provider)
    if 'fixed_temperature' not in config:
        return DEFAULT_TEMPERATURE if temperature is None else temperature
    fixed = config['fixed_temperature']
    if temperature is not None and temperature != fixed:
        raise ValueError(f'provider {provider!r} runs at the fixed temperature {fixed}, its API accepts '
                         f'no other; leave the temperature out instead of setting {temperature}')
    return fixed


def thinking_fields(provider, thinking):
    """The request fields that switch the reasoning phase on (True) or off (False) at this provider.

    Each API names the switch differently, so the config holds the fields (thinking_on,
    thinking_off). None sends nothing: the provider's own default applies.
    """
    if thinking is None:
        return {}
    key = 'thinking_on' if thinking else 'thinking_off'
    config = provider_config(provider)
    if key not in config:
        raise ValueError(f'provider {provider!r} cannot switch the reasoning phase '
                         f'{"on" if thinking else "off"}: its config has no {key}')
    return config[key]


def json_mode_style(provider, json_mode):
    """How this provider enforces a JSON answer ('json_object', 'json_schema'), or None if json_mode is off."""
    if not json_mode:
        return None
    style = provider_config(provider)['json_mode']
    if style == NO_JSON_MODE:
        raise ValueError(f'provider {provider!r} cannot enforce JSON answers (json_mode = "{NO_JSON_MODE}" '
                         f'in its config); run without json_mode')
    return style


def run_settings(provider, model=None, temperature=None, thinking=None, json_mode=False):
    """Check the settings of a new run against the provider, before anything is stored.

    Raises if the provider is not configured completely, its API key is missing or it cannot
    do what is asked (temperature, reasoning switch, JSON mode).
    :return: dict with 'model' and 'temperature' as the run will use them and 'profile'
        (request_profile), all three to be stored with the run
    """
    config = provider_config(provider)
    get_backend(provider)
    thinking_fields(provider, thinking)
    json_mode_style(provider, json_mode)
    return {'model': model or config['default_model'],
            'temperature': run_temperature(provider, temperature),
            'profile': request_profile(provider)}


def check_ready(provider, stored_profile=None):
    """Check that requests of a run can be sent; called before batches are stored.

    :param stored_profile: the profile stored when the run started (None for older runs,
        which have none). If the provider's config has changed since, the rest of the run
        would be sent differently from its beginning, so that is refused.
    """
    get_backend(provider)
    if stored_profile is None:
        return
    current = request_profile(provider)
    changed = sorted(key for key in PROFILE_KEYS if stored_profile.get(key) != current.get(key))
    if changed:
        raise ValueError(f'the config of provider {provider!r} has changed since this run started '
                         f'({", ".join(changed)}); restore it to continue the run')


def list_models(provider=DEFAULT_PROVIDER):
    """Return the model ids a provider offers (to look up the exact name for a run)."""
    return sorted(get_backend(provider).list_models())


# --- one batch ----------------------------------------------------------------------------

def render_prompt(template, topic):
    """Insert the topic into a prompt template.

    str.replace instead of str.format: the template contains JSON braces,
    which format() would try to interpret as placeholders.
    """
    return template.replace('{THEMA}', topic)


def annotate_batch(system_prompt, items, *, provider=DEFAULT_PROVIDER, model=None,
                   temperature=None, thinking=None, json_mode=False):
    """Send one batch of comments and return the answer.

    :param system_prompt: rendered prompt (see render_prompt)
    :param items: list of dicts as the prompt describes them, e.g. {'id': 17, 'text': '...'}
    :param provider: key of PROVIDERS
    :param model: model id at that provider; None means the provider's default model
    :param temperature: None means the provider's fixed temperature or the default of the config
    :param thinking: True/False switches the reasoning phase on/off with the fields the
        provider's config names for it; None sends nothing, the provider's default applies
    :param json_mode: True lets the server enforce a JSON answer, the way the provider's config
        says (json_mode). Without it the model copies quotes verbatim and sometimes leaves a
        '"' inside a string unescaped (27.11.)
    :return: dict with
        'model':   model name as reported by the API (can differ from the requested one)
        'raw':     the answer as a dict in the shape of the provider's API, including what it
                   returns of the reasoning and the token usage (for batch.raw_response),
                   None on error
        'content': the answer text, None on error
        'parsed':  the answer as JSON (dict), None if it is not valid JSON
        'error':   None, or a short description of what went wrong
    Never raises for API or parsing problems: a failed batch is recorded and resent later.
    Settings the provider cannot fulfil do raise (ValueError); run_settings finds them earlier.
    """
    config = provider_config(provider)
    temperature = run_temperature(provider, temperature)
    request = {
        'model': model or config['default_model'],
        'system': system_prompt,
        'user': json.dumps(items, ensure_ascii=False),
        'temperature': None if 'fixed_temperature' in config else temperature,
        'fields': merge(config.get('request', {}), thinking_fields(provider, thinking)),
        'json_mode': json_mode_style(provider, json_mode),
        'schema': ANSWER_SCHEMA,
    }
    try:
        answer = get_backend(provider).complete(request)
    except BackendError as error:
        logger.warning('request failed: %s', error)
        return {'model': None, 'raw': None, 'content': None, 'parsed': None, 'error': str(error)}

    result = {'model': answer['model'], 'raw': answer['raw'], 'content': answer['content'],
              'parsed': None, 'error': None}
    try:
        result['parsed'] = parse_json(answer['content'])
    except ValueError as error:
        # the stop reason tells a cut-off answer (length limit) from a malformed one
        logger.warning('answer is not valid JSON (model stopped with %r): %s', answer['stop'], error)
        result['error'] = f'invalid JSON (model stopped with {answer["stop"]!r}): {error}'
    return result


def parse_json(content):
    """Parse the model's answer as a JSON object, tolerating a Markdown code fence around it."""
    text = content.strip()
    match = CODE_FENCE.match(text)
    if match:
        text = match.group(1)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f'expected a JSON object, got {type(data).__name__}')
    return data
