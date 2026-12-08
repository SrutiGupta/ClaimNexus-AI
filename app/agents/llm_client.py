import json
import logging

from openai import AzureOpenAI, OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import Settings, get_settings

logger = logging.getLogger("claims.llm")
settings = get_settings()


def _create_client(config: Settings):
    if config.llm_provider == "azure_openai":
        config.require_llm_configuration()
        return AzureOpenAI(
            api_key=config.azure_openai_api_key,
            azure_endpoint=config.azure_openai_endpoint,
            api_version=config.azure_openai_api_version,
        )
    if config.llm_provider == "gemini":
        config.require_llm_configuration()
        from google import genai

        return genai.Client(api_key=config.gemini_api_key)
    config.require_llm_configuration()
    return OpenAI(api_key=config.openai_api_key)


def _resolve_model(config: Settings, requested_model: str | None) -> str:
    if requested_model:
        return requested_model
    if config.llm_provider == "azure_openai":
        if not config.azure_openai_deployment:
            raise ValueError("AZURE_OPENAI_DEPLOYMENT is required for Azure OpenAI")
        return config.azure_openai_deployment
    if config.llm_provider == "gemini":
        return config.gemini_model
    return config.llm_model


def _completion_parameters(*, config: Settings, model: str | None, system_prompt: str, user_prompt: str, schema_name: str, json_schema: dict, temperature: float) -> dict:
    parameters = {
        "model": _resolve_model(config, model),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_schema", "json_schema": {"name": schema_name, "schema": json_schema, "strict": True}},
    }
    if config.llm_provider != "azure_openai":
        parameters["temperature"] = temperature
    return parameters


def _gemini_response_text(resp) -> str:
    """Extract text from a google-genai response across SDK versions."""
    text = getattr(resp, "text", None)
    if text:
        return text
    candidates = getattr(resp, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            part_text = getattr(part, "text", None)
            if part_text:
                return part_text
    return ""


def _gemini_structured_call(*, system_prompt: str, user_prompt: str, schema_name: str, json_schema: dict, model: str | None, temperature: float) -> dict:
    from google.genai import types

    schema_hint = json.dumps(json_schema, ensure_ascii=False)
    prompt = (
        f"{user_prompt}\n\n"
        "Respond with ONLY a single minified JSON object (no markdown fences, no commentary) "
        f"that conforms to this JSON schema named '{schema_name}':\n{schema_hint}"
    )
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        response_mime_type="application/json",
    )
    resp = get_client().models.generate_content(
        model=_resolve_model(settings, model),
        contents=prompt,
        config=config,
    )
    content = _gemini_response_text(resp)
    if not content:
        raise ValueError("Gemini returned an empty response")
    return json.loads(content)


def _gemini_chat_completion(*, system_prompt: str, user_prompt: str, model: str | None, temperature: float) -> str:
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
    )
    resp = get_client().models.generate_content(
        model=_resolve_model(settings, model),
        contents=user_prompt,
        config=config,
    )
    return _gemini_response_text(resp)


_client = None


def get_client():
    global _client
    if _client is None:
        _client = _create_client(settings)
    return _client


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
def structured_call(*, system_prompt: str, user_prompt: str, schema_name: str, json_schema: dict, model: str | None = None, temperature: float = 0.0) -> dict:
    """Call the LLM and force a structured JSON response matching json_schema.
    Raises on malformed output after retries so the orchestrator can route the
    claim to an exception queue rather than silently proceeding."""
    if settings.llm_provider == "gemini":
        return _gemini_structured_call(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_name=schema_name,
            json_schema=json_schema,
            model=model,
            temperature=temperature,
        )
    resp = get_client().chat.completions.create(
        **_completion_parameters(config=settings, model=model, system_prompt=system_prompt, user_prompt=user_prompt, schema_name=schema_name, json_schema=json_schema, temperature=temperature)
    )
    content = resp.choices[0].message.content
    return json.loads(content)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
def chat_completion(*, system_prompt: str, user_prompt: str, model: str | None = None, temperature: float = 0.2) -> str:
    settings.require_llm_configuration()
    if settings.llm_provider == "gemini":
        return _gemini_chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            temperature=temperature,
        )
    resp = get_client().chat.completions.create(
        model=_resolve_model(settings, model),
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=temperature,
    )
    return resp.choices[0].message.content or ""
