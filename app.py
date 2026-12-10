"""Точка входа Streamlit: streamlit run app.py   (Streamlit Cloud → Main file path: app.py)

Запускает «Робот-ұстаз» — платформу с 3D-роботом-репетитором (streamlit_app/streamlit_app.py):
вход и регистрация, классы по коду, баллы 3/2/1/0, журнал, рейтинг, гость; робот говорит
подсказки голосом и двигает губами. Подсказки — Claude API или Qwen3.5-0.8B.
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parent / "streamlit_app" / "streamlit_app.py"), run_name="__main__")
