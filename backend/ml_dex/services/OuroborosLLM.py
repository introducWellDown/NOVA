"""
Клиент Ouroboros — локального автономного агента с HTTP API.

Контракт API (проверен на живом сервере):
    POST /api/tasks {description, memory_mode: "empty"} -> {ok, task_id, status}
    GET  /api/tasks/{task_id} -> {status: scheduled|running|completed|failed, result, ...}

memory_mode="empty" — задача выполняется в чистом контексте и не сохраняется
в долгосрочную память агента; идеально для разовой аналитики метрик.

Интерфейс совместим с ожиданиями остального кода:
    llm.with_structured_output(PydanticModel) -> obj с .ainvoke(messages) -> PydanticModel
    llm.ainvoke(messages)                     -> obj с .content (текст)

messages — список строк или объектов с атрибутом .content.
Валидация JSON выполняется вручную через Pydantic (model_validate_json),
с предварительной очисткой ответа агента от markdown-обёрток (_extract_json).
"""
import asyncio
import json
import logging
import re
from types import SimpleNamespace
from typing import Any, List, Type

import httpx
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)


def _messages_to_prompt(messages: List[Any]) -> str:
    """Склеивает сообщения (строки или объекты с .content) в один промпт."""
    parts = []
    for m in messages:
        content = getattr(m, "content", m)
        parts.append(str(content))
    return "\n\n".join(parts)


def _extract_json(text: str) -> str:
    """Извлекает чистый JSON из ответа агента.

    Автономные агенты часто добавляют пояснения или оборачивают ответ
    в markdown-блок ```json ... ``` — вырезаем чистые данные перед Pydantic.
    """
    match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
    if match:
        return match.group(1)
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return match.group(0)
    return text.strip()


class OuroborosLLM:
    """Клиент Ouroboros, совместимый с интерфейсом ainvoke / with_structured_output."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout: int = 300):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    # ------------------------------------------------------------------ #
    #  Низкоуровневое взаимодействие с API Ouroboros
    # ------------------------------------------------------------------ #
    async def _create_task(self, description: str) -> str:
        """Создаёт задачу в Ouroboros и возвращает task_id."""
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/api/tasks",
                json={
                    "description": description,
                    # empty — чистый контекст, задача не сохраняется
                    # в долгосрочную память агента
                    "memory_mode": "empty",
                },
                timeout=30.0,
            )
            response.raise_for_status()
            data = response.json()
            task_id = data.get("task_id")
            if not task_id:
                raise RuntimeError(f"Ouroboros не вернул task_id: {data}")
            return task_id

    async def _wait_for_task(self, task_id: str) -> str:
        """Опрашивает статус задачи каждые 2 секунды до completed/failed."""
        async with httpx.AsyncClient() as client:
            for _ in range(max(1, self.timeout // 2)):
                response = await client.get(
                    f"{self.base_url}/api/tasks/{task_id}", timeout=30.0)
                response.raise_for_status()
                data = response.json()

                status = data.get("status")
                if status == "completed":
                    result = data.get("result", "")
                    if isinstance(result, (dict, list)):
                        return json.dumps(result, ensure_ascii=False)
                    return str(result or "")
                if status in ("failed", "error", "cancelled"):
                    raise RuntimeError(
                        f"Задача Ouroboros завершилась со статусом {status}: "
                        f"{data.get('error') or data.get('reason_code')}")

                await asyncio.sleep(2)

            raise TimeoutError("Превышено время ожидания ответа от Ouroboros")

    async def _run(self, prompt: str) -> str:
        logger.info("Отправка задачи в Ouroboros...")
        task_id = await self._create_task(prompt)
        logger.info(f"Задача Ouroboros создана: {task_id}. Ожидание...")
        result = await self._wait_for_task(task_id)
        logger.info(f"Ответ от Ouroboros получен (задача {task_id})")
        return result

    # ------------------------------------------------------------------ #
    #  Совместимый интерфейс
    # ------------------------------------------------------------------ #
    async def ainvoke(self, messages: List[Any]) -> Any:
        """Обычный текстовый ответ."""
        text = await self._run(_messages_to_prompt(messages))
        return SimpleNamespace(content=text.strip())

    def with_structured_output(self, schema: Type[BaseModel]) -> "_OuroborosStructured":
        """Возвращает объект, чей ainvoke(messages) отдаёт валидированный
        экземпляр Pydantic-модели (замена .with_structured_output LangChain)."""
        return _OuroborosStructured(self, schema)


class _OuroborosStructured:
    def __init__(self, client: OuroborosLLM, schema: Type[BaseModel]):
        self.client = client
        self.schema = schema
        self.json_instruction = (
            "\n\nКРИТИЧЕСКИ ВАЖНО: Твой финальный ответ (result) должен быть строго валидным "
            "JSON-объектом, соответствующим следующей JSON-схеме, без какого-либо "
            "дополнительного текста, markdown-обёрток (```json) или пояснений: "
            f"{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
        )

    async def ainvoke(self, messages: List[Any]) -> BaseModel:
        prompt = _messages_to_prompt(messages) + self.json_instruction
        raw = await self.client._run(prompt)
        clean = _extract_json(raw)
        try:
            return self.schema.model_validate_json(clean)
        except ValidationError as e:
            logger.error(f"Ошибка валидации ответа Ouroboros: {e}")
            logger.error(f"Сырой ответ: {clean[:2000]}")
            raise ValueError(
                f"Ответ от Ouroboros не соответствует схеме {self.schema.__name__}")
