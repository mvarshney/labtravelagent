"""OpenAI LLM provider."""

from __future__ import annotations

import json
from typing import Any

from openai import OpenAI


class OpenAILLMProvider:
    """OpenAI GPT-4 provider with JSON response format."""

    def __init__(self, api_key: str, model: str = "gpt-4o"):
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def invoke(
        self,
        system_prompt: str,
        user_message: str,
        agent_type: str = "",
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        return json.loads(content)
