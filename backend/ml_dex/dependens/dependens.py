from fastapi import Request, HTTPException, status, Depends, Query
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from datetime import date
from typing import Any, List
from ml_dex.repositorys.MetricsRepository import MetricsRepository
from ml_dex.models.AnalyzeService_models import FetchAnalyzeQuery
import secrets


# Базовая авторизация
security = HTTPBasic()


def get_fetch_query(
    start_date: date = Query(...),
    end_date: date = Query(...),
    products: List[str] = Query(default=[])
) -> FetchAnalyzeQuery:
    return FetchAnalyzeQuery(start_date=start_date, end_date=end_date, products=products)


async def get_metric_repo(request: Request) -> MetricsRepository:
    """
    Получает репозиторий из app.state (созданный один раз в lifespan).
    """
    if not hasattr(request.app.state, "repo"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Репозиторий не инициализирован"
        )
    return request.app.state.repo


async def get_llm(request: Request) -> Any:
    """
    Получает ЛЛМ из app.state (созданный один раз в lifespan).
    """
    if getattr(request.app.state, "llm", None) is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ЛЛМ не инициализирована"
        )
    return request.app.state.llm


async def verify_basic_auth(
    request: Request,
    credentials: HTTPBasicCredentials = Depends(security)
):
    """
    Проверяет Basic Auth. Логин и пароль берутся из app.state.settings.
    """
    settings = request.app.state.settings

    # Безопасное сравнение строк (защита от timing attacks)
    is_correct_username = secrets.compare_digest(
        credentials.username,
        settings.BASIC_AUTH_USERNAME
    )
    is_correct_password = secrets.compare_digest(
        credentials.password,
        settings.BASIC_AUTH_PASSWORD
    )

    if not (is_correct_username and is_correct_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверные учетные данные",
            headers={"WWW-Authenticate": "Basic"},
        )

    return credentials.username
