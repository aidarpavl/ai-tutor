"""🎓 Подсказчик — ИИ-репетитор, который не даёт ответы, а учит решать.

Запуск:  streamlit run app.py
"""
from __future__ import annotations

import io
import os

import streamlit as st

from tutor.agent import AGENT_MODELS, DEFAULT_AGENT_MODEL, TutorAgent
from tutor.engine import TutorEngine
from tutor.prompts import HINT_LEVEL_NAMES
from tutor.qwen_backend import MODEL_ID, OpenAICompatBackend, TransformersBackend

st.set_page_config(
    page_title="Подсказчик — ИИ-репетитор",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------- мобильный CSS
st.markdown(
    """
<style>
#MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden;}
.block-container {padding: 1rem 0.8rem 6rem 0.8rem; max-width: 760px;}
html, body, [class*="css"] {font-size: 17px;}
[data-testid="stChatMessage"] {padding: 0.6rem 0.7rem; border-radius: 16px; margin-bottom: 0.4rem;}
[data-testid="stChatMessageContent"] p {line-height: 1.5; margin-bottom: 0.3rem;}
.stButton > button {width: 100%; min-height: 46px; border-radius: 14px; font-weight: 600;
                    padding: 0.3rem 0.4rem; font-size: 0.92rem; white-space: nowrap;}
/* кнопки действий остаются в одну строку даже на телефоне */
.actions [data-testid="stHorizontalBlock"], div[data-testid="stHorizontalBlock"]:has(.stButton) {
    flex-wrap: nowrap !important; gap: 0.4rem !important;}
div[data-testid="stHorizontalBlock"]:has(.stButton) > div,
div[data-testid="stHorizontalBlock"]:has(.stButton) [data-testid="stColumn"] {
    min-width: 0 !important; width: auto !important; flex: 1 1 0 !important;}
.hero {text-align:center; margin: 0.2rem 0 0.6rem 0;}
.hero h1 {font-size: 1.7rem; margin: 0;}
.hero p {color: #6b7280; margin: 0.2rem 0 0 0; font-size: 0.95rem;}
.ladder {display:flex; gap:6px; justify-content:center; margin: 0.3rem 0 0.8rem 0;}
.step {flex:1; max-width:90px; text-align:center; font-size:0.72rem; padding:6px 2px; border-radius:10px;
       background:#eef2ff; color:#6b7280;}
.step.on {background:#4f46e5; color:white; font-weight:700;}
@media (max-width: 480px) {
  .hero h1 {font-size: 1.4rem;}
  .stButton > button {font-size: 0.78rem; min-height: 44px; padding: 0.2rem 0.1rem;}
  .step {font-size: 0.62rem;}
}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------- настройки
def secret(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name, default)


ss = st.session_state
ss.setdefault("messages", [])  # {"role","content","image"?}
ss.setdefault("level", 1)
ss.setdefault("mode", "chat")  # chat | check
ss.setdefault("log", [])

with st.sidebar:
    st.header("⚙️ Настройки")
    backend_choice = st.radio(
        "Где работает Qwen3.5-0.8B",
        ["Внутри приложения (transformers)", "Отдельный сервер (Ollama / vLLM)"],
        index=1 if secret("QWEN_BACKEND") == "openai" else 0,
    )
    if backend_choice.startswith("Отдельный"):
        base_url = st.text_input("Адрес сервера", secret("QWEN_BASE_URL", "http://localhost:11434/v1"))
        qwen_model = st.text_input("Имя модели", secret("QWEN_MODEL", "qwen3.5:0.8b"))
        qwen_key = secret("QWEN_API_KEY", "none")
    st.divider()
    st.subheader("🤖 Агент-наставник (Claude)")
    key_from_secrets = secret("ANTHROPIC_API_KEY")
    if key_from_secrets:
        st.success("Ключ Anthropic подключён из секретов")
        api_key = key_from_secrets
    else:
        api_key = st.text_input("Ключ Anthropic API (необязательно)", type="password",
                                help="Без ключа репетитор работает только на Qwen с программным фильтром.")
    use_agent = st.toggle("Включить агента", value=bool(api_key), disabled=not api_key)
    agent_model = st.selectbox("Модель агента", AGENT_MODELS,
                               index=AGENT_MODELS.index(secret("AGENT_MODEL", DEFAULT_AGENT_MODEL))
                               if secret("AGENT_MODEL", DEFAULT_AGENT_MODEL) in AGENT_MODELS else 0)
    show_log = st.toggle("Показывать работу агента (для учителя)", value=False)


@st.cache_resource(show_spinner="Загружаю Qwen3.5-0.8B… (первый раз 1–3 минуты)")
def load_local_backend():
    return TransformersBackend(MODEL_ID)


def get_backend():
    if backend_choice.startswith("Отдельный"):
        return OpenAICompatBackend(base_url, qwen_model, qwen_key)
    return load_local_backend()


def get_agent():
    if use_agent and api_key:
        try:
            return TutorAgent(api_key, agent_model)
        except Exception as e:
            st.warning(f"Агент не запустился: {e}")
    return None


def to_jpeg(uploaded) -> bytes:
    from PIL import Image

    img = Image.open(uploaded).convert("RGB")
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


# ----------------------------------------------------------------------- шапка
agent_badge = "🤖 + агент Claude" if (use_agent and api_key) else "работает на Qwen3.5-0.8B"
st.markdown(
    f"""<div class="hero"><h1>🎓 Подсказчик</h1>
<p>Не даю ответы — помогаю дойти до них самому · {agent_badge}</p></div>""",
    unsafe_allow_html=True,
)
steps = "".join(
    f'<div class="step {"on" if i <= ss.level else ""}">{HINT_LEVEL_NAMES[i]}</div>' for i in range(1, 5)
)
st.markdown(f'<div class="ladder">{steps}</div>', unsafe_allow_html=True)

if not ss.messages:
    with st.chat_message("assistant", avatar="🎓"):
        st.markdown(
            "Привет! 👋 Пришли задачу текстом или **фото** (скрепка в поле ввода). "
            "Я не скажу ответ, но помогу шаг за шагом дойти до него самому 💪"
        )

for m in ss.messages:
    with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🎓"):
        if m.get("image"):
            st.image(m["image"], width=220)
        st.markdown(m["content"])

if show_log and ss.log:
    with st.expander("🔍 Работа агента и фильтра"):
        for line in ss.log[-12:]:
            st.caption(line)


# ---------------------------------------------------------------------- логика
def run_tutor(user_text: str, image: bytes | None = None, level_bump: bool = False):
    ss.messages.append({"role": "user", "content": user_text, "image": image})
    try:
        engine = TutorEngine(get_backend(), get_agent())
        level = ss.level + 1 if level_bump else engine.suggest_level(user_text, ss.level)
        with st.spinner("Думаю над подсказкой… 🤔"):
            history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
            result = engine.respond(history, level, image)
        ss.level = result.level
        ss.messages.append({"role": "assistant", "content": result.reply})
        ss.log.extend(result.log)
    except Exception as e:
        ss.messages.pop()
        st.error(f"Не получилось получить ответ модели: {e}")
        st.stop()
    st.rerun()


# Кнопки действий
if ss.messages:
    c1, c2, c3 = st.columns(3)
    if c1.button("💡 Подсказка", width="stretch"):
        run_tutor("Дай, пожалуйста, ещё подсказку 🙏", level_bump=True)
    if c2.button("✅ Проверь", width="stretch"):
        ss.mode = "check"
        st.rerun()
    if c3.button("🆕 Новая", width="stretch"):
        ss.messages, ss.level, ss.mode, ss.log = [], 1, "chat", []
        st.rerun()

placeholder = "Напиши свой ответ — я помогу проверить…" if ss.mode == "check" else "Задача или вопрос…"
prompt = st.chat_input(placeholder, accept_file=True, file_type=["jpg", "jpeg", "png", "webp"])

if prompt:
    text = (prompt.text or "").strip()
    img = to_jpeg(prompt.files[0]) if prompt.files else None
    if not text and img:
        text = "Вот моя задача на фото. Помоги разобраться."
    if text:
        if ss.mode == "check":
            text = f"Мой ответ: {text}. Проверь, пожалуйста, правильно ли я решил."
            ss.mode = "chat"
        run_tutor(text, img)
