"""Программный фильтр «утечки ответа». Работает без интернета и без ключа."""
from __future__ import annotations

import re

_ANSWER_PHRASES = re.compile(
    r"(правильн\w*\s+(ответ|вариант)|^\s*\**\s*ответ\s*[:\-—]|\bответ\s*[:—]|"
    r"\bответ\s+(будет|равен|—|-)|"
    r"(correct|final)\s+answer|^\s*answer\s*[:\-]|"
    r"дұрыс жауап|жауабы\s*[:—])",
    re.IGNORECASE | re.MULTILINE,
)

# «Итак, x = 5», «значит ответ 12», «получаем x = -3.5»
_CONCLUSION_EQ = re.compile(
    r"(итак|значит|следовательно|получаем|получится|получилось|таким образом|therefore|so)\W{0,3}"
    r"[^.?!\n]{0,25}?\b[a-zа-я]\w{0,3}\s*=\s*-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?\s*(?:[.!]|$)",
    re.IGNORECASE | re.MULTILINE,
)


# «…и выйдет 5», «будет равно 12.»
_CONCLUSION_NUM = re.compile(
    r"\b(выйдет|выходит|получится|получаем|равно|равен|равна|будет)\s+(равно\s+)?-?\d+(?:[.,]\d+)?\s*[.!?]?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s.lower()).replace(",", ".")


def rule_check(reply: str, level: int, plan: dict | None = None, student_text: str = "") -> tuple[bool, str]:
    """Возвращает (утечка?, причина)."""
    if _ANSWER_PHRASES.search(reply):
        return True, "фраза с готовым ответом"

    if level < 4 and _CONCLUSION_EQ.search(reply):
        return True, "вывод вида «значит x = …»"

    if level < 4 and _CONCLUSION_NUM.search(reply):
        return True, "итоговое число в конце фразы"

    if plan and plan.get("student_answer_status") != "correct":
        reply_n = _norm(reply)
        student_n = _norm(student_text)
        for item in plan.get("forbidden", []) or []:
            item = str(item).strip()
            if not item:
                continue
            if re.fullmatch(r"-?\d+(?:[.,]\d+)?", item):
                # голое число: опасно, только если его нет в условии ученика
                num = item.replace(",", ".")
                if num in student_n:
                    continue
                if re.search(rf"(?<![\d.]){re.escape(num)}(?![\d.])", reply.replace(",", ".")):
                    return True, f"в тексте есть итоговое число {item}"
            elif len(item) >= 3 and _norm(item) in reply_n and _norm(item) not in student_n:
                return True, f"в тексте есть «{item}»"

    return False, ""
