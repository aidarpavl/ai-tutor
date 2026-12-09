"""Сердце репетитора: Qwen пишет, агент планирует и проверяет, фильтр страхует."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .guard import rule_check
from .prompts import (
    GUIDANCE_NO_AGENT,
    QWEN_REWRITE_PROMPT,
    QWEN_SYSTEM_PROMPT,
    QWEN_TURN_TEMPLATE,
)

FALLBACK_REPLIES = {
    1: "Давай разберёмся вместе 💡 Что в задаче дано и что именно нужно найти? Напиши своими словами.",
    2: "Подумай, какое правило или формула связывает то, что дано, с тем, что нужно найти. Какое правило тебе приходит в голову? 🤔",
    3: "Попробуй сделать только первый шаг и напиши мне, что получилось — я проверю, верно ли ты двигаешься 👣",
    4: "Возьми похожую, но более простую задачу и реши её. Потом сделай так же со своей. Что получилось на простом примере?",
}

_MORE_HINT = re.compile(r"(ещё|еще|другую)\s+подсказ|не\s+понима|не\s+получа|не\s+знаю|помоги|stuck|another hint", re.I)


@dataclass
class TutorResult:
    reply: str
    level: int
    plan: dict | None = None
    log: list[str] = field(default_factory=list)


class TutorEngine:
    def __init__(self, backend, agent=None, history_window: int = 8):
        self.backend = backend
        self.agent = agent
        self.history_window = history_window

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _guidance(level: int, plan: dict | None) -> str:
        if not plan:
            return GUIDANCE_NO_AGENT[level]
        parts = [f"Цель подсказки: {plan.get('next_hint_goal', GUIDANCE_NO_AGENT[level])}"]
        if plan.get("student_progress"):
            parts.append(f"Что ученик уже сделал: {plan['student_progress']}")
        if plan.get("misconception"):
            parts.append(f"Ошибка ученика (укажи на место, не исправляй за него): {plan['misconception']}")
        status = plan.get("student_answer_status", "none")
        if status == "correct":
            parts.append("Ученик назвал ВЕРНЫЙ ответ — похвали его и спроси, как он может это проверить.")
        elif status in ("incorrect", "partial"):
            parts.append("Ответ ученика пока неверный — не называй правильный, предложи проверить шаги.")
        if plan.get("draft_hint"):
            parts.append(f"Образец хорошей подсказки (перескажи своими словами): {plan['draft_hint']}")
        return "\n".join(parts)

    def _build_messages(self, history: list[dict], level: int, plan: dict | None, image: bytes | None):
        recent = history[-self.history_window:]
        msgs = [{"role": "system", "content": QWEN_SYSTEM_PROMPT}]
        for i, m in enumerate(recent):
            content = m["content"]
            is_last = i == len(recent) - 1
            if is_last and m["role"] == "user":
                content = content + "\n\n" + QWEN_TURN_TEMPLATE.format(
                    level=level, guidance=self._guidance(level, plan)
                )
            msg = {"role": m["role"], "content": content}
            if is_last and image:
                msg["image"] = image
            msgs.append(msg)
        return msgs

    def _check(self, reply: str, level: int, plan: dict | None, student_text: str, log: list[str]):
        leak, why = rule_check(reply, level, plan, student_text)
        if leak:
            log.append(f"🛡️ Фильтр: {why}")
            return True, ""
        if self.agent and plan:
            try:
                g = self.agent.guard(reply, plan)
            except Exception as e:  # сеть/ключ — не ломаем урок
                log.append(f"⚠️ Агент-проверяющий недоступен: {e}")
                return False, ""
            if g["leak"] or g["wrong"]:
                log.append(f"🛡️ Агент: {g['reason'] or 'утечка ответа'}")
                return True, g.get("safe_reply", "")
        return False, ""

    # --------------------------------------------------------------------- main
    def suggest_level(self, user_text: str, current: int) -> int:
        if _MORE_HINT.search(user_text):
            return min(4, current + 1)
        return current

    def respond(self, history: list[dict], level: int, image: bytes | None = None) -> TutorResult:
        log: list[str] = []
        student_text = " ".join(m["content"] for m in history if m["role"] == "user")
        level = max(1, min(4, level))

        plan = None
        if self.agent:
            try:
                plan = self.agent.plan(history, level, image)
                level = plan.get("hint_level", level)
                log.append(f"🧭 Агент: уровень {level}, цель — {plan.get('next_hint_goal', '')}")
            except Exception as e:
                log.append(f"⚠️ Агент недоступен, работаю только на Qwen: {e}")
                plan = None

        msgs = self._build_messages(history, level, plan, image)
        reply = self.backend.chat(msgs)
        if not reply.strip():
            reply = FALLBACK_REPLIES[level]

        leak, safe = self._check(reply, level, plan, student_text, log)
        if leak:
            msgs.append({"role": "assistant", "content": reply})
            msgs.append({"role": "user", "content": QWEN_REWRITE_PROMPT.format(level=level, bad_reply=reply[:400])})
            retry = self.backend.chat(msgs)
            leak2, safe2 = self._check(retry, level, plan, student_text, log)
            if not leak2 and retry.strip():
                reply = retry
                log.append("✍️ Qwen переписала подсказку")
            else:
                reply = safe2 or safe or (plan or {}).get("draft_hint") or FALLBACK_REPLIES[level]
                # Черновик агента тоже прогоняем через фильтр
                if rule_check(reply, level, plan, student_text)[0]:
                    reply = FALLBACK_REPLIES[level]
                log.append("🔁 Показана безопасная подсказка")

        return TutorResult(reply=reply, level=level, plan=plan, log=log)
