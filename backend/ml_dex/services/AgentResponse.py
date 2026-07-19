import logging
from typing import Dict, Any, Union

from pydantic import ValidationError

from ml_dex.config.settings import get_settings
from ml_dex.config.promts import prompt_manager
from ml_dex.models.AnalyzeService_models import MetricsAnalysisResult
from ml_dex.services.OuroborosLLM import OuroborosLLM

logger = logging.getLogger(__name__)


class AgentResponse:
    """Аналитика метрик через агента Ouroboros (замена GigaChat)."""

    def __init__(self, llm: OuroborosLLM):
        settings = get_settings()
        self.chat = llm
        self.system_prompt = prompt_manager.get(settings.PROMPT_NAME)
        # Структурированная обёртка: JSON-схема добавляется в промпт,
        # ответ агента валидируется через Pydantic.
        self.structured_chat = self.chat.with_structured_output(
            MetricsAnalysisResult)

    async def get_response_from_ai(
        self,
        metrics_info: str,
        parse_json: bool = False
    ) -> Union[str, Dict[str, Any]]:
        messages = [self.system_prompt, metrics_info]

        if parse_json:
            try:
                logger.info(
                    "Запрос структурированного JSON ответа у Ouroboros...")
                result: MetricsAnalysisResult = await self.structured_chat.ainvoke(messages)
                logger.info(
                    "Структурированный ответ получен и валидирован.")
                return result.model_dump()
            except ValidationError as e:
                logger.error(f"Ошибка валидации структуры ответа: {e}")
                raise ValueError(
                    "Ответ от Ouroboros не соответствует схеме MetricsAnalysisResult")
            except Exception as e:
                logger.error(
                    f"Ошибка при вызове структурированной модели: {e}")
                raise
        else:
            logger.info("Запрос обычного текстового ответа у Ouroboros...")
            response = await self.chat.ainvoke(messages)
            return response.content.strip()
