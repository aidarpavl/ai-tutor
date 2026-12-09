"""Запуск Qwen3.5-0.8B.

Два способа:
* TransformersBackend — модель качается с HuggingFace и работает прямо внутри
  приложения (CPU или GPU). Ничего дополнительно ставить не нужно.
* OpenAICompatBackend — модель уже запущена отдельно (Ollama, vLLM, llama.cpp,
  LM Studio) и доступна по OpenAI-совместимому адресу. Удобно, если
  на сервере Streamlit мало памяти.
"""
from __future__ import annotations

import base64
import io
import os
import re
from typing import Iterable

import requests

MODEL_ID = "Qwen/Qwen3.5-0.8B"

# Рекомендованные Qwen параметры для режима без размышлений (с карточки модели),
# температура чуть ниже — для репетитора важнее аккуратность.
GEN_KWARGS = dict(temperature=0.7, top_p=0.95, top_k=20)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def clean_reply(text: str) -> str:
    text = _THINK_RE.sub("", text)
    text = text.replace("<think>", "").replace("</think>", "")
    return text.strip()


def _to_content(text: str, image_bytes: bytes | None, for_openai: bool):
    if not image_bytes:
        return text
    if for_openai:
        b64 = base64.b64encode(image_bytes).decode()
        return [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": text},
        ]
    from PIL import Image

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((896, 896))
    return [{"type": "image", "image": img}, {"type": "text", "text": text}]


class QwenBackend:
    name = "base"

    def chat(self, messages: list[dict], max_new_tokens: int = 320) -> str:  # pragma: no cover
        raise NotImplementedError


class TransformersBackend(QwenBackend):
    name = "transformers"

    def __init__(self, model_id: str = MODEL_ID):
        import torch
        import transformers as tf

        self.torch = torch
        self.model_id = model_id
        self.processor = tf.AutoProcessor.from_pretrained(model_id)

        model_cls = None
        for cls_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"):
            if hasattr(tf, cls_name):
                model_cls = getattr(tf, cls_name)
                try:
                    # bfloat16 ≈ 1.7 ГБ памяти, float32 ≈ 3.4 ГБ (быстрее на старых CPU)
                    dtype = getattr(torch, os.environ.get("QWEN_DTYPE", "bfloat16"))
                    self.model = model_cls.from_pretrained(
                        model_id, dtype=dtype, device_map="auto" if torch.cuda.is_available() else None
                    )
                    break
                except Exception:  # пробуем следующий класс
                    model_cls = None
        if model_cls is None:
            raise RuntimeError(
                "Не удалось загрузить Qwen3.5-0.8B. Обновите transformers: "
                'pip install -U "transformers @ git+https://github.com/huggingface/transformers.git@main"'
            )
        self.model.eval()

    def chat(self, messages: list[dict], max_new_tokens: int = 320) -> str:
        msgs = []
        for m in messages:
            content = _to_content(m["content"], m.get("image"), for_openai=False)
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            msgs.append({"role": m["role"], "content": content})

        inputs = self.processor.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(self.model.device)

        with self.torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=True, **GEN_KWARGS
            )
        new_tokens = out[0][inputs["input_ids"].shape[-1]:]
        return clean_reply(self.processor.decode(new_tokens, skip_special_tokens=True))


class OpenAICompatBackend(QwenBackend):
    """Ollama: base_url=http://localhost:11434/v1, model=qwen3.5:0.8b
    vLLM:   base_url=http://localhost:8000/v1,  model=Qwen/Qwen3.5-0.8B"""

    name = "openai"

    def __init__(self, base_url: str, model: str, api_key: str = "none", timeout: int = 120):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key or 'none'}"}
        self.timeout = timeout

    def chat(self, messages: list[dict], max_new_tokens: int = 320) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": m["role"], "content": _to_content(m["content"], m.get("image"), True)}
                for m in messages
            ],
            "max_tokens": max_new_tokens,
            "temperature": GEN_KWARGS["temperature"],
            "top_p": GEN_KWARGS["top_p"],
            "top_k": GEN_KWARGS["top_k"],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        r = requests.post(self.url, json=payload, headers=self.headers, timeout=self.timeout)
        r.raise_for_status()
        return clean_reply(r.json()["choices"][0]["message"]["content"] or "")


class MockBackend(QwenBackend):
    """Для тестов без модели: отдаёт заранее заданные ответы по очереди."""

    name = "mock"

    def __init__(self, replies: Iterable[str]):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], max_new_tokens: int = 320) -> str:
        self.calls.append(messages)
        return self.replies.pop(0) if self.replies else "Какой первый шаг ты бы сделал? 🤔"
