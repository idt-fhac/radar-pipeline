# backends — one module per kind of LLM API (the provider key `backend` in the config).
#
# llm_client.py talks to an API only through the Backend class below. It hands over a plain
# request and gets plain values back, so nothing outside this package knows an SDK. A new kind
# of API needs a subclass in a new module and one more branch in create_backend.

BACKENDS = ['openai', 'anthropic']

# Provider key json_mode: how a JSON answer is enforced. 'none' = this provider cannot do it.
NO_JSON_MODE = 'none'


class BackendError(RuntimeError):
    """A request failed at the API (connection, timeout, error status).

    Every backend turns the errors of its SDK into this one class, so the caller needs to
    know no SDK. The message is short enough for the log and names the SDK's error class.
    """


class Backend:
    """One LLM API, set up for one provider of the config.

    Subclasses implement connect, list_models and complete. They know no database and
    nothing about comments or prompts: text in, text out.
    """

    JSON_MODES = []  # the values of the provider key json_mode this API can enforce

    def __init__(self, config, api_key, timeout, max_retries):
        """
        :param config: the provider's entry in the config
        :param api_key: the key itself (llm_client reads it from the environment)
        :param timeout: seconds per request
        :param max_retries: how often the SDK retries connection errors, 429 and 5xx
        """
        allowed = [*self.JSON_MODES, NO_JSON_MODE]
        if config['json_mode'] not in allowed:
            raise ValueError(f'backend {config["backend"]!r} cannot enforce JSON with json_mode = '
                             f'{config["json_mode"]!r}, use one of: {", ".join(allowed)}')
        self.config = config
        self.client = self.connect(config['base_url'], api_key, timeout, max_retries)

    def connect(self, base_url, api_key, timeout, max_retries):
        """Create the client of the SDK. No request is sent here."""
        raise NotImplementedError

    def list_models(self):
        """Ids of the models the provider offers.

        :raises BackendError: if the request fails
        """
        raise NotImplementedError

    def complete(self, request):
        """Send one request and return the answer.

        :param request: dict with
            'model':       model id at the provider
            'system':      system prompt
            'user':        user message
            'temperature': float, or None if no temperature is to be sent
            'fields':      further fields of the request body, named as the API names them
                           (from the provider's config: request, thinking_on, thinking_off)
            'json_mode':   None, or how to enforce a JSON answer (one of JSON_MODES)
            'schema':      JSON schema of the answer, used with json_mode 'json_schema'
        :return: dict with
            'model':   model name as the API reports it
            'content': the answer text
            'stop':    why the model stopped, in the API's own word (e.g. 'stop', 'length',
                       'end_turn', 'max_tokens')
            'raw':     the whole answer as a JSON-serialisable dict in the API's own shape
        :raises BackendError: if the request fails
        """
        raise NotImplementedError


def create_backend(config, api_key, timeout, max_retries):
    """The Backend object for a provider entry of the config."""
    name = config['backend']
    # imported here: an SDK is only loaded if a provider uses it
    if name == 'openai':
        from radar.annotation.backends.openai_chat import OpenAIBackend
        return OpenAIBackend(config, api_key, timeout, max_retries)
    if name == 'anthropic':
        from radar.annotation.backends.anthropic_messages import AnthropicBackend
        return AnthropicBackend(config, api_key, timeout, max_retries)
    raise ValueError(f'unknown backend {name!r}, known: {", ".join(BACKENDS)}')
