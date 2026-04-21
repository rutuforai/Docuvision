"""
llm_extractor.py

LLM fallback for fields that came back with low confidence.
Tries OpenAI first, then Anthropic. If neither key is set, does nothing.
"""

from __future__ import annotations

import json
from typing import Optional, Tuple

from loguru import logger

from app.config import settings
from app.schemas import ExtractedField


class LLMExtractor:
    def __init__(self):
        self.client = None
        self.provider = None
        self._init_client()

    def _init_client(self) -> None:
        if settings.openai_api_key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=settings.openai_api_key)
                self.provider = "openai"
                logger.info("OpenAI LLM fallback ready")
            except ImportError:
                logger.warning("openai package not installed")
        elif settings.anthropic_api_key:
            try:
                from anthropic import Anthropic
                self.client = Anthropic(api_key=settings.anthropic_api_key)
                self.provider = "anthropic"
                logger.info("Anthropic LLM fallback ready")
            except ImportError:
                logger.warning("anthropic package not installed")

    def is_available(self) -> bool:
        return self.client is not None and settings.llm_fallback_enabled

    def extract_field(
        self,
        field_name: str,
        context_text: str,
        aliases: list[str] | None = None,
    ) -> Tuple[Optional[ExtractedField], int, float]:
        if not self.is_available():
            return None, 0, 0.0

        aliases_str = f" (also known as: {', '.join(aliases)})" if aliases else ""
        prompt = f"""Extract {field_name}{aliases_str} from the text below.
Return JSON only: {{"{field_name}": "value"}} or null if not found.

Text: {context_text[:3000]}
"""

        try:
            tokens_used = 0
            cost_usd = 0.0

            if self.provider == "openai":
                resp = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                content = resp.choices[0].message.content
                tokens_used = resp.usage.total_tokens if resp.usage else 0
                cost_usd = tokens_used * 0.15 / 1_000_000
                source = "llm_gpt4o_mini"

            elif self.provider == "anthropic":
                resp = self.client.messages.create(
                    model="claude-3-haiku-20240307",
                    max_tokens=1024,
                    temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                )
                content = resp.content[0].text
                tokens_used = resp.usage.output_tokens + resp.usage.input_tokens
                cost_usd = (resp.usage.input_tokens * 0.25 + resp.usage.output_tokens * 1.25) / 1_000_000
                source = "llm_claude_haiku"

            else:
                return None, 0, 0.0

            if not content:
                return None, tokens_used, cost_usd

            result = json.loads(content)
            value = result.get(field_name)
            if not value:
                return None, tokens_used, cost_usd

            return ExtractedField(value=str(value), confidence=0.75, source=source), tokens_used, cost_usd

        except Exception as e:
            logger.warning("LLM extract failed for %s: %s", field_name, e)
            return None, 0, 0.0


llm_extractor = LLMExtractor()
