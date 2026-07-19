from typing import List
from datetime import date
from fastapi import APIRouter, Depends, HTTPException, Query, status
from typing_extensions import Annotated

from typing import Any

from ml_dex.dependens.dependens import get_metric_repo, get_llm, verify_basic_auth
from ml_dex.repositorys.MetricsRepository import MetricsRepository
from ml_dex.models.MetricsRepository_models import FetchMetricsQuery
from ml_dex.services.DashboardService import DashboardService

router = APIRouter(
    prefix="/dashboard",
    tags=["Dashboard"],
    dependencies=[Depends(verify_basic_auth)]
)

# Кэш инсайтов в памяти процесса: ключ — (start, end, products)
_insights_cache: dict = {}


def _cache_key(start_date: date, end_date: date, products: List[str]) -> str:
    return f"{start_date}|{end_date}|{','.join(sorted(products))}"


@router.get(
    "/summary",
    summary="Сводка для дашборда (без ИИ-инсайтов, отвечает мгновенно)",
    description=(
        "Возвращает DEX-балл, дневную динамику скорингов, детализацию по продуктам "
        "(ES/AS/CS), прогноз CatBoost, сценарии развития, потерянные средства и "
        "рекомендации. ИИ-инсайты сюда НЕ входят — они загружаются отдельно "
        "через GET /dashboard/insights, чтобы не блокировать страницу."
    )
)
async def get_dashboard_summary(
    repo: Annotated[MetricsRepository, Depends(get_metric_repo)],
    start_date: date = Query(..., description="Начало периода"),
    end_date: date = Query(..., description="Конец периода"),
    products: List[str] = Query(
        default=[], description="Фильтр по продуктам (пусто = все)"),
):
    try:
        query = FetchMetricsQuery(
            start_date=start_date,
            end_date=end_date,
            products=products,
            metrics=[]
        )
        batch = await repo.fetch_metrics(query)
        summary = await DashboardService.build_summary(
            batch.metrics,
            period=f"{start_date.isoformat()} — {end_date.isoformat()}"
        )
        return summary
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка при построении сводки дашборда: {str(e)}"
        )


@router.get(
    "/insights",
    summary="ИИ-инсайты агента Ouroboros (асинхронный блок)",
    description=(
        "Неочевидные находки агента Ouroboros по компактным агрегатам "
        "(недельная динамика, аномальные дни, паттерны дней недели). "
        "Работает над предвычисленными агрегатами, а не сырыми данными, "
        "поэтому отвечает за десятки секунд. Результат кэшируется по периоду "
        "и набору продуктов — повторные запросы мгновенны."
    )
)
async def get_dashboard_insights(
    repo: Annotated[MetricsRepository, Depends(get_metric_repo)],
    llm: Annotated[Any, Depends(get_llm)],
    start_date: date = Query(..., description="Начало периода"),
    end_date: date = Query(..., description="Конец периода"),
    products: List[str] = Query(
        default=[], description="Фильтр по продуктам (пусто = все)"),
):
    key = _cache_key(start_date, end_date, products)
    if key in _insights_cache:
        return {"insights": _insights_cache[key], "cached": True}

    try:
        query = FetchMetricsQuery(
            start_date=start_date,
            end_date=end_date,
            products=products,
            metrics=[]
        )
        batch = await repo.fetch_metrics(query)
        insights = await DashboardService.insights_only(llm, batch.metrics)
        _insights_cache[key] = insights
        return {"insights": insights, "cached": False}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка при генерации инсайтов: {str(e)}"
        )
