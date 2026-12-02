# openai_chat.py — OpenAI-compatible chat completion APIs (IDT, KI:connect, vLLM, OpenAI itself).

from openai import OpenAI, OpenAIError

from radar.annotation.backends import Backend, BackendError


class OpenAIBackend(Backend):
    JSON_MODES = ['json_object', 'json_schema']

    def connect(self, base_url, api_key, timeout, max_retries):
        return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries)

    def list_models(self):
        try:
            return [model.id for model in self.client.models.list()]
        except OpenAIError as error:
            raise BackendError(f'{type(error).__name__}: {error}') from error

    def complete(self, request):
        arguments = {}
        if request['temperature'] is not None:
            arguments['temperature'] = request['temperature']
        if request['json_mode'] == 'json_object':    # any valid JSON object
            arguments['response_format'] = {'type': 'json_object'}
        elif request['json_mode'] == 'json_schema':  # exactly the object the schema describes
            arguments['response_format'] = {'type': 'json_schema', 'json_schema': {
                'name': 'answer', 'strict': True, 'schema': request['schema']}}
        try:
            stream = self.client.chat.completions.create(
                model=request['model'],
                messages=[
                    {'role': 'system', 'content': request['system']},
                    {'role': 'user', 'content': request['user']},
                ],
                stream=True,
                stream_options={'include_usage': True},
                # fields the SDK has no parameter for go into the request body as they are
                extra_body=request['fields'],
                **arguments,
            )
            raw = collect_stream(stream)
        except OpenAIError as error:
            raise BackendError(f'{type(error).__name__}: {error}') from error

        choice = raw['choices'][0]
        return {'model': raw['model'], 'content': choice['message']['content'],
                'stop': choice['finish_reason'], 'raw': raw}


def collect_stream(stream):
    """Join a streamed answer into one dict shaped like a non-streamed response.

    Streaming keeps the connection busy while the model is still reasoning; the IDT proxy
    closes connections that stay silent for about 50 s (18.11.).
    """
    model = None
    content, reasoning = [], []
    finish_reason = None
    usage = None
    for chunk in stream:
        model = model or chunk.model
        if chunk.usage is not None:  # last chunk, only with stream_options include_usage
            usage = chunk.usage.model_dump(mode='json')
        for choice in chunk.choices:
            delta = choice.delta
            if delta.content:
                content.append(delta.content)
            thought = getattr(delta, 'reasoning', None) or getattr(delta, 'reasoning_content', None)
            if thought:
                reasoning.append(thought)
            finish_reason = choice.finish_reason or finish_reason
    message = {'role': 'assistant', 'content': ''.join(content), 'reasoning': ''.join(reasoning) or None}
    return {'model': model, 'stream': True, 'usage': usage,
            'choices': [{'index': 0, 'message': message, 'finish_reason': finish_reason}]}
