"""Прогон интерфейса Streamlit с подменённой моделью."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

import tutor.qwen_backend as qb  # noqa: E402


def test_app_flow(monkeypatch):
    os.environ["QWEN_BACKEND"] = "openai"
    replies = iter(["Что нужно найти в задаче? 🤔", "Подумай, как убрать +5 слева?"])
    monkeypatch.setattr(qb.OpenAICompatBackend, "chat", lambda self, msgs, max_new_tokens=320: next(replies))

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    at.chat_input[0].set_value("Реши 3x + 5 = 20").run()
    assert not at.exception
    texts = [m.markdown[0].value for m in at.chat_message if m.markdown]
    assert any("Что нужно найти" in t for t in texts)

    at.button[0].click().run()  # «💡 Подсказка»
    assert not at.exception
    assert at.session_state.level == 2
