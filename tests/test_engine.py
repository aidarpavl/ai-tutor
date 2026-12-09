"""Тесты логики репетитора без настоящей модели: python -m pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tutor.engine import FALLBACK_REPLIES, TutorEngine  # noqa: E402
from tutor.guard import rule_check  # noqa: E402
from tutor.qwen_backend import MockBackend, clean_reply  # noqa: E402

PROBLEM = [{"role": "user", "content": "Реши уравнение 3x + 5 = 20"}]


class FakeAgent:
    def __init__(self, leak_verdicts=None):
        self.leak_verdicts = list(leak_verdicts or [])

    def plan(self, history, level, image=None):
        return {
            "problem": "3x + 5 = 20",
            "hidden_solution": "x = 5",
            "forbidden": ["5", "x = 5", "x=5"],
            "student_answer_status": "none",
            "hint_level": level,
            "next_hint_goal": "понять, что надо изолировать x",
            "draft_hint": "Что мешает x остаться одному в левой части? 🤔",
        }

    def guard(self, reply, plan):
        leak = self.leak_verdicts.pop(0) if self.leak_verdicts else False
        return {"leak": leak, "wrong": False, "reason": "тест", "safe_reply": "Безопасная подсказка агента?"}


def test_good_hint_passes():
    good = "Давай вместе 💡 Какое число мешает x слева и как от него избавиться?"
    r = TutorEngine(MockBackend([good])).respond(PROBLEM, 1)
    assert r.reply == good and not r.log


def test_answer_phrase_triggers_rewrite():
    backend = MockBackend(["Ответ: x = 5", "Что будет, если перенести число вправо? 🤔"])
    r = TutorEngine(backend).respond(PROBLEM, 1)
    assert "Ответ" not in r.reply and len(backend.calls) == 2


def test_double_leak_uses_fallback():
    backend = MockBackend(["Итак, x = 5.", "Правильный ответ 5"])
    r = TutorEngine(backend).respond(PROBLEM, 2)
    assert r.reply == FALLBACK_REPLIES[2]


def test_forbidden_number_caught_with_agent():
    backend = MockBackend(["Получится 15, потом раздели и выйдет 5?", "Подумай, что делать с +5? 🤔"])
    r = TutorEngine(backend, FakeAgent()).respond(PROBLEM, 1)
    # «выйдет 5» — утечка; «+5» из условия — можно
    assert r.reply == "Подумай, что делать с +5? 🤔"


def test_agent_guard_leak_replaced():
    backend = MockBackend(["Подсказка 1?", "Подсказка 2?"])
    r = TutorEngine(backend, FakeAgent([True, True])).respond(PROBLEM, 1)
    assert r.reply == "Безопасная подсказка агента?"


def test_level4_allows_analog_example():
    leak, _ = rule_check("Смотри: 2y + 4 = 10, значит y = 3. Сделай так же!", 4)
    assert not leak


def test_more_hint_raises_level():
    e = TutorEngine(MockBackend([]))
    assert e.suggest_level("не понимаю", 1) == 2
    assert e.suggest_level("ещё подсказку", 4) == 4


def test_guidance_attached_to_last_user_message():
    backend = MockBackend(["ok?"])
    TutorEngine(backend).respond(PROBLEM, 3)
    last = backend.calls[0][-1]["content"]
    assert "Уровень подсказки: 3" in last and backend.calls[0][0]["role"] == "system"


def test_clean_think():
    assert clean_reply("<think>секрет</think>\nПодсказка?") == "Подсказка?"
