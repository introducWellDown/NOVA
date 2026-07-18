import logging

logger = logging.getLogger(__name__)


def create_llm(settings):
    """Создаёт клиент GigaChat. Импорт внутри функции, чтобы сервис
    мог работать и без установленной библиотеки langchain_gigachat."""
    from langchain_gigachat import GigaChat

    params_llm = GigaChat(
        base_url=settings.BASE_URL,
        cert_file=settings.CERT_FILE,
        key_file=settings.KEY_FILE,
        credentials=settings.GIGA_API_KEY,
        verify_ssl_certs=settings.VERIFY_SSL_CERTS,
        scope=settings.SCOPE,
        model=settings.MODEL,
        temperature=settings.TEMPERATURE,
        timeout=settings.TIMEOUT,
        max_tokens=settings.MAX_TOKENS,
        top_p=settings.TOP_P,
        repetition_penalty=settings.REPET_PENALTY,
    )
    return params_llm
