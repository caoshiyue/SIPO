import os
import openai
import asyncio
import functools
import random
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
import json
# Assume `api_key.py` defines the `API_CONFIGS` dictionary.
from api_key import API_CONFIGS
import time
LOG_FILE = "openai_log.json"
CONTENT_FILTER_FALLBACK_MODEL = "openai:gpt-4o-mini"

# --- 0. Request/response preprocessing and parser functions ---
# (These functions remain the same as in the original code)

def _preprocess_openai_o_series(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Preprocessor for o1, o3, o4 models."""

    kwargs['messages'] = [
        {**msg, 'role': 'user'} if msg.get('role') == 'system' else msg
        for msg in kwargs.get('messages', [])
    ]
    kwargs['temperature'] = kwargs.get('temperature', 1.0)
    kwargs['max_tokens'] = kwargs.get('max_tokens', 8000)
    kwargs.pop('top_p', None)
    return kwargs

def _preprocess_thinking_stream(kwargs: Dict[str, Any], thinking_params: Dict[str, Any]) -> Dict[str, Any]:
    """Preprocessor for models that support 'thinking' via extra_body."""
    kwargs['stream'] = True
    kwargs['extra_body'] = kwargs.get('extra_body', {})
    kwargs['extra_body'].update(thinking_params)
    return kwargs

async def default_chat_parser(completion, is_stream: bool) -> str:
    """Generic parser: supports both streaming and non-streaming."""
    thinking_content, answer_content = "", ""
    if is_stream:
        async for chunk in completion:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                thinking_content += delta.reasoning_content
            if hasattr(delta, "content") and delta.content:
                answer_content += delta.content
    else:
        message = completion.choices[0].message
        answer_content = message.content or ""

    if thinking_content:
        return f"<Thinking>{thinking_content}</Thinking>\\n{answer_content}"
    return answer_content

async def default_response_parser(response, is_stream: bool) -> str:
    """Generic parser: supports both streaming and non-streaming."""
    if is_stream:
        raise Exception("Streaming is not implemented")
    else:
        message = response.output[-1].content[0].text

    return message

async def deepseek_chat_parser(completion, is_stream: bool) -> str:
    """DeepSeek-specific parser (assuming non-streaming here for simplicity)."""
    message = completion.choices[0].message
    answer_content = message.content or ""
    if hasattr(message, "reasoning_content"):
        thinking = message.reasoning_content
    else:
        thinking=None
    if thinking:
        return f"<Thinking>{thinking}</Thinking>\\n{answer_content}"
    return answer_content


# --- 1. Centralized configuration (refactored) ---

PROVIDER_LOGIC = {
    "openai": {
        "modes": {
            "default": {"request_preprocessor": None}
        },
        "response_parser": default_chat_parser
    },
    "o1": {
        "modes": {
            "default": {"request_preprocessor": _preprocess_openai_o_series}
        },
        "response_parser": default_chat_parser
    },
    "o3": {
        "modes": {
            "default": {"request_preprocessor": _preprocess_openai_o_series}
        },
        "response_parser": default_chat_parser
    },
    "ali": {
        "modes": {
            "R": { # Reasoning mode
                "request_preprocessor": functools.partial(
                    _preprocess_thinking_stream,
                    thinking_params={"enable_thinking": True, "thinking_budget": 16000}
                )
            },
            "default": { # Default mode
                "request_preprocessor":  lambda kwargs: {**kwargs, "extra_body":{"enable_thinking": False}}
            }
        },
        "response_parser": default_chat_parser
    },
    "claude": {
        "modes": {
            "R": { # Reasoning Mode
                 "request_preprocessor": functools.partial(
                    _preprocess_thinking_stream,
                    thinking_params={"thinking": {"type": "enabled", "budget_tokens": 4000}}
                )
            },
            "default": {
                "request_preprocessor": None
            }
        },
        "response_parser": default_chat_parser
    },
    "ds": {
        "modes": {"default": {"request_preprocessor": None}},
        "response_parser": deepseek_chat_parser
    },
    "minimax": {
        "modes": {
            "default": {"request_preprocessor": lambda kwargs: {**kwargs, "stream": True}}
        },
        "response_parser": default_chat_parser
    },
    # OpenAI-compatible local / remote providers (`api_key.API_CONFIGS` local / remote)
    "local": {
        "modes": {"default": {"request_preprocessor": None}},
        "response_parser": default_chat_parser,
    },
    "remote": {
        "modes": {"default": {"request_preprocessor": None}},
        "response_parser": default_chat_parser,
    },
}


# --- 2. Shared decorators ---
# (No changes here)

def async_adapter(func):
    """Decorator to run an async function in a sync context if no event loop is running."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                return func(*args, **kwargs)
        except RuntimeError:
            pass
        return asyncio.run(func(*args, **kwargs))
    return wrapper

def retry(max_retries=3, delay=0.0, exceptions=(Exception,)):
    """Decorator to retry a function upon catching specific exceptions."""
    import logging
    _log = logging.getLogger(__name__)

    def decorator(func):
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            retries = 0
            while retries < max_retries:
                try:
                    return await func(*args, **kwargs)
                except exceptions as e:
                    retries += 1
                    _log.warning(
                        "Function %s failed, retry %s/%s: %s",
                        func.__name__,
                        retries,
                        max_retries,
                        e,
                    )
                    if retries >= max_retries:
                        _log.warning("Function %s reached max retries, failing.", func.__name__)
                        raise
                    await asyncio.sleep(delay)
        return async_wrapper
    return decorator

# --- 3. ProviderConfig & Service (Partially REFACTORED) ---

@dataclass
class ProviderConfig:
    """Holds all configuration for a specific API provider."""
    base_url: str
    api_keys: List[str]
    # The preprocessor is no longer stored here, it's looked up dynamically.
    
class LLMApiService:
    """A unified service to interact with various LLM APIs."""

    def __init__(self):
        # This part is simplified as we don't need to store the preprocessor anymore
        self.provider_configs = {
            provider_name: ProviderConfig(
                base_url=config_data["base_url"],
                api_keys=config_data["api_keys"]
            )
            for provider_name, config_data in API_CONFIGS.items()
        }
        self.clients = {
            provider: [
                openai.AsyncOpenAI(base_url=config.base_url, api_key=key,timeout=60)
                for key in config.api_keys if key
            ]
            for provider, config in self.provider_configs.items()
        }

    def _get_client(self, provider: str) -> openai.AsyncOpenAI:
        """Gets a random client for the specified provider."""
        client_list = self.clients.get(provider)
        if not client_list:
            client_list = self.clients.get("default")
            if not client_list:
                raise ValueError(f"Provider '{provider}' or default provider not configured or has no valid API keys.")
        return random.choice(client_list)

    # Preprocessing logic
    def _parse_and_prepare_request(self, model: str, **kwargs) -> tuple[str, str, str, dict]:
        """Parse the model string and apply preprocessors.

        `#xxx` suffixes in the model name (such as `#test` / `#partner`) are
        only used to distinguish test/partner and are stripped before the API
        request is sent.
        """
        try:
            model_and_mode = model.split("@", 1)
            full_model_name = model_and_mode[0]
            mode = model_and_mode[1].upper() if len(model_and_mode) > 1 else "default"
            # Strip aliases such as `#test` / `#partner`; the API call uses the
            # same base model.
            if "#" in full_model_name:
                full_model_name = full_model_name.split("#", 1)[0]

            provider, model_name = full_model_name.split(":", 1)
        except ValueError:
            provider = "default"
            model_name = model
            mode = "default"

        # Dynamic lookup for the preprocessor based on mode.
        provider_logic = PROVIDER_LOGIC.get(provider, {})
        modes_config = provider_logic.get("modes", {})
        mode_logic = modes_config.get(mode, modes_config.get("default", {}))
        
        preprocessor = mode_logic.get("request_preprocessor")
        request_kwargs = {"model": model_name, **kwargs}
        if preprocessor:
            request_kwargs = preprocessor(request_kwargs)
        # If the agent (`prompts.py`) already provides a system message, use it;
        # otherwise add a default system message here.
        if "messages" in request_kwargs:
            msgs = list(request_kwargs["messages"])
            if not msgs or msgs[0].get("role") != "system":
                default_system = "You are a helpful assistant."
                request_kwargs["messages"] = [
                    {"role": "system", "content": default_system}
                ] + msgs
        if "input" in kwargs:
            request_type = "response"
        elif "messages" in kwargs:
            request_type = "completion"
        else:
            request_type = "completion"
        return provider, model_name, mode, request_kwargs, request_type
    
    # API request
    @retry(max_retries=2, delay=0.01)
    async def _perform_api_call(self, client, method: str, **request_kwargs):
        """
        Handles the API call and logs it.
        The method parameter determines which client method to call.
        """
        if method == 'completion':
            completion = await client.chat.completions.create(**request_kwargs)
        elif method == 'response':
            completion = await client.responses.create(**request_kwargs)
        elif method == 'parse':
            completion = await client.responses.parse(**request_kwargs)
        else:
            raise ValueError("Invalid API method specified.")
        
        return completion

    @staticmethod
    def _is_content_filter_error(e: Exception) -> bool:
        msg = str(e).lower()
        return "filtered" in msg or "Azure" in msg

    # Post-processing logic
    async def _process_response(self, provider: str, completion: Any, is_stream: bool, request_type: str) -> str:
        """Call the corresponding parser according to the provider."""
        if request_type == "completion":

            parser = PROVIDER_LOGIC.get(provider, {}).get("response_parser", default_chat_parser)
            return await parser(completion, is_stream)
        elif request_type == "response":
            parser = default_response_parser
            return await parser(completion, is_stream)

        
    # DEBUG logic
    def _handle_debug_log(self, model_name: str,  provider: str,  completion: Any, **request_kwargs):
            """
            Private helper used to process and write logs in DEBUG mode.
            """
            if "messages"in request_kwargs:
                request_type = "completion"
                response_content = completion.choices[0].message.content
                messages=request_kwargs["messages"]
            elif "input"  in request_kwargs:
                request_type = "response"
                response_content = completion.output[-1].content[0].text
                messages=request_kwargs["input"]
            try:
                
                # Extract token information.
                token_info = {}
                if hasattr(completion, 'usage'):
                    token_info = {
                        "prompt_tokens": getattr(completion.usage, "prompt_tokens", None) or getattr(completion.usage, "input_tokens", None),
                        "completion_tokens":  getattr(completion.usage, "completion_tokens", None) or getattr(completion.usage, "output_tokens", None),
                        "total_tokens": completion.usage.total_tokens
                    }

                # Extract the response content.

                log_entry = {
                    "model_name":model_name,
                    "provider": provider,
                    "input_messages": messages,
                    "output_message": response_content,
                    "tokens_used": token_info
                }

                # Append the log entry to the JSON file.
                with open(LOG_FILE, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(log_entry, ensure_ascii=False) + ',\\n')
                
            except Exception as e:
                print(f"Error writing to log file: {e}")

    async def text_generation(self, model: str, **kwargs) -> str:
        """Main method to get a chat completion. (REFACTORED)"""
        # Preprocess
        provider, model_name, mode, request_kwargs, request_type = self._parse_and_prepare_request(model,  **kwargs) #   model_name,messages already absorbed into request_kwargs
        client = self._get_client(provider)
        # API request
        try:
            completion = await self._perform_api_call(client, request_type , **request_kwargs)
        except Exception as e:
            fallback_model = CONTENT_FILTER_FALLBACK_MODEL
            if fallback_model and self._is_content_filter_error(e) and fallback_model != model:
                fb_provider, fb_model_name, fb_mode, fb_request_kwargs, fb_request_type = self._parse_and_prepare_request(
                    fallback_model,
                    **kwargs,
                )
                fb_client = self._get_client(fb_provider)
                completion = await self._perform_api_call(fb_client, fb_request_type, **fb_request_kwargs)
                if fb_mode == "DEBUG":
                    self._handle_debug_log(fb_model_name, fb_provider, completion, **fb_request_kwargs)
                is_stream = fb_request_kwargs.get('stream', False)
                return await self._process_response(fb_provider, completion, is_stream, fb_request_type)
            raise
        if mode == "DEBUG":
            self._handle_debug_log(model_name, provider,  completion,**request_kwargs)
        # Post-process
        is_stream = request_kwargs.get('stream', False)
        return await self._process_response(provider, completion, is_stream, request_type)



    # get_embedding method remains the same
    @retry(max_retries=3, delay=0.0)
    async def get_embedding(self, model: str, input: List[str], **kwargs) -> Any:
        """Gets text embeddings for a list of inputs."""
        try:
            provider, model_name = model.split(":", 1)
        except ValueError:
            provider = "default"
            model_name = model
        
        client = self._get_client(provider)
        response = await client.embeddings.create(model=model_name, input=input, **kwargs)
        return response.data


# --- 4. Global instance & public interface ---
# (No changes here)
llm_service = LLMApiService()

@async_adapter
async def openai_response(model: str, **kwargs) -> str:
    """Public-facing interface for chat completions."""

    return await llm_service.text_generation(model=model, **kwargs)

@async_adapter
async def openai_parse(model: str, **kwargs) -> str:
    """Public-facing interface for chat completions."""

    return await llm_service.parse(model=model, **kwargs)


@async_adapter
async def get_embedding(model: str, input: List[str], **kwargs) -> any:
    """Public-facing interface for text embeddings."""
    return await llm_service.get_embedding(model=model, input=input, **kwargs)


# Example
# response_qwen = await openai_response(model="ali:qwen3-235b-a22b@R", messages=messages)

