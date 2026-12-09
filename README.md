# 🎓 Подсказчик — ИИ-репетитор, который не даёт ответы

Репетитор помогает ученику **решить задачу самому**: задаёт наводящие вопросы, напоминает правила, подсказывает первый шаг, разбирает похожий пример — но **никогда не выдаёт готовый ответ**.

* 🧠 Ученику отвечает модель **Qwen3.5-0.8B** (`Qwen/Qwen3.5-0.8B`).
* 🤖 **Агент-наставник** на Claude (API Anthropic, необязательно) молча решает задачу, планирует подсказку и проверяет, не проговорилась ли Qwen.
* 🛡️ Программный фильтр ловит «Ответ: …», «значит x = 5» и просит модель переписать подсказку.
* 📱 Интерфейс сделан для телефона; задачу можно прислать **фото** (скрепка в поле ввода).
* 🪜 Лестница подсказок: наводящий вопрос → правило → первый шаг → похожий пример.

Все правила описаны в [`SUPER_PROMPT.md`](SUPER_PROMPT.md).

## Как это работает

```
Ученик ──► [Агент Claude: решает молча, выбирает уровень подсказки]
                │ указания (ученик не видит)
                ▼
           [Qwen3.5-0.8B пишет подсказку]
                ▼
     [Фильтр + агент-проверяющий: нет ли ответа?]
         │ да → Qwen переписывает → если снова утечка → безопасная подсказка
         ▼ нет
      Ученик видит подсказку
```

Без ключа Anthropic работает только Qwen + фильтр (полностью бесплатно).

## Запуск на компьютере

```bash
git clone https://github.com/<ваш-логин>/ai-tutor.git
cd ai-tutor
pip install -r requirements.txt
streamlit run app.py
```

При первом запуске модель (~1,7 ГБ) скачается с HuggingFace. Нужно около 3 ГБ свободной памяти.
Откройте на телефоне адрес `Network URL`, который покажет Streamlit (телефон и компьютер в одной Wi-Fi сети).

### Быстрее: через Ollama

```bash
ollama pull qwen3.5:0.8b
streamlit run app.py
```

В приложении: ☰ → «Отдельный сервер (Ollama / vLLM)», адрес `http://localhost:11434/v1`, модель `qwen3.5:0.8b`.

## Подключение агента (ключ Anthropic)

Создайте файл `.streamlit/secrets.toml` (образец — `secrets.toml.example`):

```toml
ANTHROPIC_API_KEY = "sk-ant-..."
AGENT_MODEL = "claude-haiku-5-5"
```

Или вставьте ключ в боковом меню приложения (он хранится только до закрытия вкладки).
⚠️ Никогда не загружайте `secrets.toml` в GitHub — он уже добавлен в `.gitignore`.

## Публикация на Streamlit Community Cloud

1. Загрузите проект в GitHub (см. ниже).
2. Зайдите на [share.streamlit.io](https://share.streamlit.io) → **Create app** → выберите репозиторий, файл `app.py`.
3. **Advanced settings → Secrets** — вставьте содержимое `secrets.toml` с ключом.
4. **Deploy**. Получите ссылку вида `https://ваш-репетитор.streamlit.app` — открывается на любом телефоне.

> На бесплатном Streamlit Cloud мало памяти, поэтому модель грузится в `bfloat16` (~1,7 ГБ) и отвечает 10–40 секунд.
> Если приложение падает по памяти — запустите Qwen на своём сервере через Ollama/vLLM и укажите в секретах
> `QWEN_BACKEND = "openai"`, `QWEN_BASE_URL`, `QWEN_MODEL`.

## Загрузка в GitHub

```bash
cd ai-tutor
git remote add origin https://github.com/<ваш-логин>/ai-tutor.git
git branch -M main
git push -u origin main
```

## Тесты

```bash
pip install pytest
python -m pytest -q
```

## Структура

```
app.py                 — интерфейс Streamlit (мобильный)
SUPER_PROMPT.md        — супер-промпт: все правила репетитора
tutor/prompts.py       — рабочие промпты для Qwen и агента
tutor/qwen_backend.py  — запуск Qwen3.5-0.8B (transformers или Ollama/vLLM)
tutor/agent.py         — агент-наставник на Claude
tutor/guard.py         — фильтр утечки ответа
tutor/engine.py        — логика: план → подсказка → проверка
tests/                 — тесты
```
