"""Агент-наставник на Claude (API Anthropic).

Работает за кулисами: решает задачу молча, планирует подсказку для Qwen
и проверяет готовый ответ Qwen на «утечку» решения.
"""
from __future__ import annotations

import base64
import json
import re

from .prompts import AGENT_GUARD_PROMPT, AGENT_PLANNER_PROMPT

DEFAULT_AGENT_MODEL = "claude-haiku-5-5"
AGENT_MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


class TutorAgent:
    def __init__(self, api_key: str, model: str = DEFAULT_AGENT_MODEL):
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def _ask(self, system: str, messages: list[dict], max_tokens: int = 900) -> dict:
        resp = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, system=system, messages=messages
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return _parse_json(text)

    @staticmethod
    def _history_as_text(history: list[dict]) -> str:
        lines = []
        for m in history[-12:]:
            who = "Ученик" if m["role"] == "user" else "Репетитор"
            lines.append(f"{who}: {m['content']}")
        return "\n".join(lines)

    def plan(self, history: list[dict], level: int, image: bytes | None = None) -> dict:
        content: list[dict] = []
        if image:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.b64encode(image).decode(),
                    },
                }
            )
        content.append({"type": "text", "text": "Диалог:\n" + self._history_as_text(history)})
        plan = self._ask(AGENT_PLANNER_PROMPT.format(level=level), [{"role": "user", "content": content}])
        try:
            plan["hint_level"] = max(1, min(4, int(plan.get("hint_level", level))))
        except (TypeError, ValueError):
            plan["hint_level"] = level
        plan.setdefault("forbidden", [])
        return plan

    def guard(self, reply: str, plan: dict) -> dict:
        prompt = AGENT_GUARD_PROMPT.format(
            problem=plan.get("problem", ""),
            hidden_solution=plan.get("hidden_solution", ""),
            level=plan.get("hint_level", 1),
            answer_status=plan.get("student_answer_status", "none"),
            reply=reply,
        )
        result = self._ask("Ты строгий проверяющий. Отвечай только JSON.", [{"role": "user", "content": prompt}], 600)
        return {
            "leak": bool(result.get("leak")),
            "wrong": bool(result.get("wrong")),
            "reason": result.get("reason", ""),
            "safe_reply": result.get("safe_reply", ""),
        }
