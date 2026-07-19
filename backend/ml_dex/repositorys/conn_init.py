import logging

logger = logging.getLogger(__name__)


def create_llm(settings):
    """Создаёт LLM-клиент проекта — локальный автономный агент Ouroboros.

    GigaChat полностью удалён из проекта: вся генерация инсайтов и аналитики
    выполняется через HTTP API Ouroboros (см. ml_dex/services/OuroborosLLM.py).
    """
    from ml_dex.services.OuroborosLLM import OuroborosLLM

    logger.info(
        f"LLM-провайдер: Ouroboros ({settings.OUROBOROS_BASE_URL})")
    return OuroborosLLM(
        base_url=settings.OUROBOROS_BASE_URL,
        timeout=settings.OUROBOROS_TIMEOUT,
    )
