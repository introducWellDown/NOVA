import os
import yaml
import logging

from ml_dex.config.settings import get_settings

logger = logging.getLogger(__name__)


class PromptManager:
    """Загрузчик системных промптов из переменной окружения."""

    def __init__(self):
        self._version: str = "unknown"
        self._prompts: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        settings = get_settings()
        yaml_content = settings.PROMPTS_YAML

        if not yaml_content:
            raise ValueError(
                "Переменная PROMPTS_YAML не задана. "
                "Поместите содержимое promts.yaml в .env.local или переменные окружения."
            )

        data = yaml.safe_load(yaml_content)

        if not isinstance(data, dict):
            raise ValueError(
                "YAML должен содержать словарь на верхнем уровне.")

        self._version = data.get("version", "unknown")
        raw_prompts = data.get("llm", {}).get("system_prompts", {})

        for name, text in raw_prompts.items():
            cleaned = text.strip()
            if cleaned.startswith('"""') and cleaned.endswith('"""'):
                cleaned = cleaned[3:-3].strip()
            self._prompts[name] = cleaned

        logger.info(
            f"Промпты загружены. Версия: {self._version} | Ключи: {list(self._prompts.keys())}")

    def get(self, prompt_name: str) -> str:
        """Получить промпт по имени."""
        if prompt_name not in self._prompts:
            raise KeyError(
                f"Промпт '{prompt_name}' не найден. Доступные: {list(self._prompts.keys())}")
        return self._prompts[prompt_name]

    @property
    def version(self) -> str:
        return self._version

    def reload(self) -> None:
        """Перечитать YAML с диска (для hot-reload без рестарта)."""
        self._load()
        logger.info(f"Промпты перезагружены. Новая версия: {self._version}")


# Синглтон для удобного импорта
prompt_manager = PromptManager()
