import os
import sys
from pydantic import field_validator, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional
from pydantic import FilePath
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus


def get_base_dir() -> Path:
    """
    Определяет базовую директорию для поиска конфигурации.
    - Если запущено как .exe (PyInstaller) — папка, где лежит main.exe
    - Если запущено как Python-скрипт — папка, где лежит settings.py
    """
    if getattr(sys, 'frozen', False):
        # Запущено как собранный .exe
        return Path(sys.executable).parent
    else:
        # Запущено как обычный Python-скрипт
        return Path(__file__).resolve().parent


BASE_DIR = get_base_dir()

# Логика поиска файла настроек
env_file_name = os.getenv("ENV_FILE_NAME")

if not env_file_name:
    # Ищем файлы в порядке приоритета
    if (BASE_DIR / ".env.local").exists():
        env_file_name = ".env.local"
    elif (BASE_DIR / ".env").exists():
        env_file_name = ".env"
    # Если ничего не нашли — env_file_name остаётся None

# Формируем путь к файлу
if env_file_name:
    env_file_path = BASE_DIR / env_file_name
    actual_env_file = str(env_file_path) if env_file_path.exists() else None
else:
    actual_env_file = None


class Settings(BaseSettings):
    """
        Класс конфигурации приложения, загружающий настройки из переменных 
        окружения и `.env` файлов с использованием `pydantic-settings`.

        Логика поиска конфигурации:
            1. Проверяется переменная окружения `ENV_FILE_NAME`.
            2. Если она не задана, ищутся файлы `.env.local` и `.env` в базовой директории
            (папка с `.exe` при запуске через PyInstaller, либо папка скрипта при обычном запуске).
            3. Найденный файл передается в `SettingsConfigDict`.

        Attributes:
            # --- Настройки FastAPI и Uvicorn ---
            APP_TITLE (str): Название сервиса (отображается в Swagger UI / OpenAPI).
            APP_VERSION (str): Текущая версия сервиса.
            APP_HOST (str): Хост (IP-адрес), на котором слушает Uvicorn (по умолчанию '0.0.0.0').
            APP_PORT (int): Порт, на котором слушает Uvicorn (по умолчанию 8080).
            APP_RELOAD (bool): Флаг автоматической перезагрузки сервера при изменении кода.

            # --- База данных ---
            DATABASE_URL (str): DSN (URL) для подключения к базе данных.
            DB_POOL_SIZE (int): Размер пула соединений с базой данных.

            # --- Kafka ---
            KAFKA_BROKERS (str): Адреса брокеров Kafka (строка, брокеры через запятую).
            KAFKA_TOPIC (str): Название топика Kafka для чтения сообщений.
            KAFKA_GROUP_ID (str): Идентификатор группы консьюмеров (Consumer Group ID).

            # --- GigaChat (LLM) ---
            GIGA_API_KEY (str): Авторизационный ключ (API-ключ) для доступа к API GigaChat.
            VERIFY_SSL_CERTS (bool): Флаг проверки SSL-сертификатов при обращении к API.
            SCOPE (str): Область доступа (Scope) для авторизации в GigaChat API.
            MODEL (str): Название используемой LLM-модели.
            TEMPERATURE (float): Параметр температуры генерации (отвечает за случайность).
            TIMEOUT (float): Таймаут ожидания ответа от LLM API в секундах.
            MAX_TOKENS (str): Максимальное количество токенов в генерируемом ответе.
            TOP_P (float): Параметр nucleus sampling (альтернатива температуре).
            REPET_PENALTY (float): Штраф за повторение токенов (Repetition Penalty).

            # --- Промпты (LLM Prompts) ---
            PROMPT_NAME (str): Имя или идентификатор активного системного промпта.
            PROMPTS_YAML (str): Путь к YAML-файлу или строка с конфигом шаблонов промптов.

            # --- Аутентификация (Basic Auth) ---
            BASIC_AUTH_USERNAME (str): Логин для базовой HTTP-аутентификации сервиса.
            BASIC_AUTH_PASSWORD (str): Пароль для базовой HTTP-аутентификации сервиса.

            # --- Метрики (Metrics Rules) ---
            METRIC_CONFIG_YAML (str): Путь к YAML-файлу или строка с конфигом правил для метрик.

            # --- Настройки FastAPI ---
            APP_TITLE: str 
            APP_VERSION: str

            # --- Настройки Uvicorn (сервера) ---
            APP_HOST: str 
            APP_PORT: int 
            APP_RELOAD: bool 
    """

    # --- Настройки FastAPI ---
    APP_TITLE: str = "ML DEX Service"
    APP_VERSION: str = "0.5.0"

    # --- Настройки Uvicorn (сервера) ---
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8080
    APP_RELOAD: bool = False

    # DB
    # DB
    DB_DRIVER: str = "postgresql+asyncpg"  # или просто postgresql
    DB_HOST: str = "localhost"
    DB_PORT: int = 5432
    DB_USER: str = "postgres"
    DB_PASSWORD: str = "postgres"
    DB_NAME: str = "po_helper"
    DB_SCHEMA: str = "mlDex"
    DB_POOL_SIZE: int = 10

    # KAFKA
    KAFKA_BROKERS: Optional[str | None] = None
    KAFKA_TOPIC: Optional[str | None] = None
    KAFKA_GROUP_ID: Optional[str | None] = None

    # GIGACHAT
    BASE_URL: Optional[str | None] = None
    CERT_FILE: Optional[str | FilePath] = None
    KEY_FILE: Optional[str | FilePath] = None
    GIGA_API_KEY: str
    VERIFY_SSL_CERTS: bool = False
    SCOPE: str = ""
    MODEL: str = ""
    TEMPERATURE: float
    TIMEOUT: float
    MAX_TOKENS: str
    TOP_P: float
    REPET_PENALTY: float

    # LLM PROMPTS
    PROMPT_NAME: str = ""
    PROMPTS_YAML: str = ""

    # BASIC AUTH
    BASIC_AUTH_USERNAME: str = ""
    BASIC_AUTH_PASSWORD: str = ""

    # METRICS RULES
    METRIC_CONFIG_YAML: str = ""

    @field_validator('DB_PASSWORD', mode='before')
    @classmethod
    def escape_password(cls, v):
        """Экранируем спецсимволы в пароле."""
        return quote_plus(v) if isinstance(v, str) else v

    @computed_field
    @property
    def DATABASE_URL(self) -> str:
        """Собирает URL для подключения к БД."""
        return (
            f"{self.DB_DRIVER}://{self.DB_USER}:{self.DB_PASSWORD}@"
            f"{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        )

    @field_validator('BASE_URL', 'CERT_FILE', 'KEY_FILE', mode='before')
    @classmethod
    def empty_str_to_none(cls, v):
        """Превращаем пустые строки из .env в None."""
        if isinstance(v, str) and not v.strip():
            return None
        return v

    model_config = SettingsConfigDict(
        env_file=actual_env_file,          # Динамический путь или None
        env_file_encoding="utf-8",
        case_sensitive=False,
        # Игнорировать лишние переменные из ОС, чтобы не падало
        extra="ignore"
    )


@lru_cache()
def get_settings() -> Settings:
    return Settings()
