# anthropic_messages.py — the Claude API (Messages API) through Anthropic's own SDK.
#
# Not through Anthropic's OpenAI-compatible endpoint: that one cannot set the effort, returns
# no thinking and no token details and is meant for trying models out (decided 30.11.).

import httpx2
from anthropic import Anthropic, AnthropicError

from radar.annotation.backends import Backend, BackendError
from radar.config import merge

# What a failed request can raise. The SDK turns failures into its own errors, except when the
# connection breaks while an answer is streamed: then the error of its HTTP library (httpx2)
# comes through as it is. Seen on 02.12., when the computer went into standby during a run.
API_ERRORS = (AnthropicError, httpx2.HTTPError, httpx2.StreamError)


class AnthropicBackend(Backend):
    JSON_MODES = ['json_schema']

    def __init__(self, config, api_key, timeout, max_retries):
        # The Messages API has no default for the length of an answer; thinking counts towards it.
        if 'max_tokens' not in config.get('request', {}):
            raise ValueError("a provider with backend 'anthropic' needs request = { max_tokens = ... } "
                             'in the config: the Claude API demands an upper limit for every answer')
        super().__init__(config, api_key, timeout, max_retries)

    def connect(self, base_url, api_key, timeout, max_retries):
        return Anthropic(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries)

    def list_models(self):
        try:
            return [model.id for model in self.client.models.list()]  # the SDK fetches further pages itself
        except API_ERRORS as error:
            raise BackendError(f'{type(error).__name__}: {error}') from error

    def complete(self, request):
        fields = dict(request['fields'])
        max_tokens = fields.pop('max_tokens')  # the only field the SDK insists on as a parameter
        if request['json_mode'] == 'json_schema':
            # merged, not assigned: the config may set output_config.effort next to it
            fields = merge(fields, {'output_config': {'format': {'type': 'json_schema',
                                                                 'schema': request['schema']}}})
        if request['temperature'] is not None:
            # into the body as well: the SDK (2.14) has no temperature parameter any more, because
            # Claude 4.7 and later reject it. Only entries for older models send one.
            fields['temperature'] = request['temperature']
        try:
            # Streamed like the OpenAI backend: a batch with thinking takes minutes, and the SDK
            # refuses a request with a large max_tokens that is not streamed.
            with self.client.messages.stream(
                model=request['model'],
                max_tokens=max_tokens,
                system=request['system'],
                messages=[{'role': 'user', 'content': request['user']}],
                # everything else (thinking, output_config, ...) goes into the request body as it is
                extra_body=fields,
            ) as stream:
                message = stream.get_final_message()  # reads the stream to its end
        except API_ERRORS as error:
            raise BackendError(f'{type(error).__name__}: {error}') from error

        raw = message.model_dump(mode='json')
        for block in raw['content']:
            # The signature of a thinking block is the encrypted reasoning, needed only to
            # continue a conversation. We never do, and it is the largest part of an answer.
            block.pop('signature', None)
        # An answer is a list of blocks: thinking blocks (a summary of the reasoning) and text.
        content = ''.join(block['text'] for block in raw['content'] if block['type'] == 'text')
        return {'model': raw['model'], 'content': content, 'stop': raw['stop_reason'], 'raw': raw}
