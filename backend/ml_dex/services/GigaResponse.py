import logging
import pprint
from typing import Dict, Any, Union
from langchain_gigachat import GigaChat
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import ValidationError

from ml_dex.config.settings import get_settings
from ml_dex.config.promts import prompt_manager
from ml_dex.models.AnalyzeService_models import MetricsAnalysisResult

logger = logging.getLogger(__name__)


class GigaResponse:
    def __init__(self, llm: GigaChat):
        settings = get_settings()
        self.chat = llm
        self.system_prompt = prompt_manager.get(settings.PROMPT_NAME)

        # Инициализируем "структурированную" обёртку один раз.
        # LangChain автоматически добавит в промпт инструкции для JSON
        # и распарсит ответ в Pydantic-модель.
        self.structured_chat = self.chat.with_structured_output(
            MetricsAnalysisResult)

    async def get_response_from_ai(
        self,
        metrics_info: str,
        parse_json: bool = False
    ) -> Union[str, Dict[str, Any]]:
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=metrics_info)
        ]

        if parse_json:
            try:
                logger.info(
                    "🟢 Запрос структурированного JSON ответа (structured=True)...")
                # 1. LLM получает скрытую инструкцию "output JSON matching schema"
                # 2. Возвращает уже распарсенный Pydantic-объект
                result: MetricsAnalysisResult = await self.structured_chat.ainvoke(messages)

                logger.info(
                    "🟢 Структурированный ответ успешно получен и валидирован.")
                # Возвращаем dict для удобной сериализации в FastAPI/JSON Response
                return result.model_dump()

            except ValidationError as e:
                logger.error(f"🔴 Ошибка валидации структуры ответа: {e}")
                raise ValueError(
                    "Ответ от GigaChat не соответствует ожидаемой схеме MetricsAnalysisResult")
            except Exception as e:
                logger.error(
                    f"🔴 Ошибка при вызове структурированной модели: {e}")
                raise
        else:
            logger.info(
                "🟢 Запрос обычного Markdown ответа (structured=False)...")
            response = await self.chat.ainvoke(messages)

            pprint.pprint(response)

            return response.content.strip()
