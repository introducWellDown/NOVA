# ml_dex/api/metrics.py
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from typing_extensions import Annotated

from ml_dex.dependens.dependens import get_metric_repo, verify_basic_auth
from ml_dex.repositorys.MetricsRepository import MetricsRepository
from ml_dex.models.metrics_models import MetricBatch
from ml_dex.models.MetricsRepository_models import FetchMetricsQuery


router = APIRouter(
    prefix="/metrics",
    tags=["Metrics"],
    dependencies=[Depends(verify_basic_auth)]
)


@router.post(
    "/upload",
    response_model=dict,
    status_code=status.HTTP_201_CREATED,
    summary="Загрузить пакет метрик",
    description="Загружает батч метрик в базу данных с валидацией"
)
async def upload_metrics(
    batch: MetricBatch,
    repo: Annotated[MetricsRepository, Depends(get_metric_repo)]
):
    """
    Эндпоинт для загрузки метрик.

    Валидация происходит автоматически через Pydantic:
    - Проверка типов данных
    - Проверка длины строк (min_length, max_length)
    - Проверка диапазона значений (ge=0)
    - Проверка формата даты
    """
    try:
        await repo.add_multiple(batch)
        return {
            "status": "success",
            "message": f"Успешно загружено {len(batch.metrics)} метрик"
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка при загрузке метрик: {str(e)}"
        )


@router.get(
    "/fetch",
    response_model=MetricBatch,
    summary="Получить метрики с фильтрацией",
    description="Возвращает метрики за период с опциональной фильтрацией по продуктам и метрикам"
)
async def fetch_metrics(
    query: Annotated[FetchMetricsQuery, Depends()],
    repo: Annotated[MetricsRepository, Depends(get_metric_repo)]
):
    """
    Эндпоинт для получения метрик.

    Валидация через Pydantic:
    - Проверка формата дат
    - Проверка длины списков (max_length=100)
    """
    try:
        result = await repo.fetch_metrics(query)
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка при получении метрик: {str(e)}"
        )


@router.get(
    "/product-names",
    response_model=List[str],
    summary="Получить уникальные продукты",
    description="Возвращает список всех уникальных продуктов из таблицы metrics"
)
async def get_product_names(
    repo: Annotated[MetricsRepository, Depends(get_metric_repo)]
):
    """
    Получение списка уникальных продуктов.
    """
    try:
        products = await repo.fetch_distinct_product_values()
        return products
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка при получении продуктов: {str(e)}"
        )


@router.get(
    "/metric-names",
    response_model=List[str],
    summary="Получить уникальные названия метрик",
    description="Возвращает список всех уникальных названий метрик"
)
async def get_metric_names(
    repo: Annotated[MetricsRepository, Depends(get_metric_repo)]
):
    """
    Получение списка уникальных названий метрик.
    """
    try:
        metrics = await repo.fetch_distinct_metric_values()
        return metrics
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка при получении названий метрик: {str(e)}"
        )
