# ml_dex/main.py
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from ml_dex.config.settings import get_settings
from ml_dex.logging import setup_app_logging
from ml_dex.repositorys.MetricsRepository import MetricsRepository
from ml_dex.api.router import api_router


logger = logging.getLogger(__name__)
settings = get_settings()

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@asynccontextmanager
async def app_lifespan(app: FastAPI):
    """
    Lifespan приложения: инициализация SQLite-репозитория и (опционально) LLM.
    """
    setup_app_logging(level="INFO")

    # Сохраняем настройки в app.state для доступа из зависимостей
    app.state.settings = settings

    logger.info("🟢 Старт сервиса")

    # Инициализация репозитория (SQLite, таблица создаётся автоматически)
    repo = await MetricsRepository.create()
    app.state.repo = repo

    # Инициализация LLM (опционально — сервис работает и без него)
    try:
        from ml_dex.repositorys.conn_init import create_llm
        app.state.llm = create_llm(settings)
        logger.info("🟢 LLM (GigaChat) инициализирована")
    except Exception as e:
        app.state.llm = None
        logger.warning(f"⚠️ LLM не инициализирована (работаем без ИИ): {e}")

    logger.info("🟢 Сервис полностью запущен")

    yield

    logger.info("🔴 Сервис остановлен")


app = FastAPI(
    lifespan=app_lifespan,
    title=settings.APP_TITLE,
    version=settings.APP_VERSION
)

# CORS — чтобы фронтенд мог обращаться к API с любого origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)

# Раздача фронтенда (http://localhost:8080/)
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR),
              html=True), name="frontend")


if __name__ == "__main__":
    import sys
    import multiprocessing

    multiprocessing.freeze_support()

    is_frozen = getattr(sys, 'frozen', False)

    if is_frozen:
        uvicorn.run(
            app,
            host=settings.APP_HOST,
            port=settings.APP_PORT,
            reload=settings.APP_RELOAD
        )
    else:
        uvicorn.run(
            "main:app",
            host=settings.APP_HOST,
            port=settings.APP_PORT,
            reload=True
        )
