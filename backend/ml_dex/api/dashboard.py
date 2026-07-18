from typing import List
from datetime import date
from fastapi import APIRouter, Depends, HTTPException, Query, status
from typing_extensions import Annotated

from ml_dex.dependens.dependens import get_metric_repo, verify_basic_auth
from ml_dex.repositorys.MetricsRepository import MetricsRepository
from ml_dex.models.MetricsRepository_models import FetchMetricsQuery
from ml_dex.services.DashboardService import DashboardService

router = APIRouter(
    prefix="/dashboard",
    tags=["Dashboard"],
    dependencies=[Depends(verify_basic_auth)]
)


@router.get(
    "/summary",
    summary="Полная сводка для дашборда",
    description=(
        "Возвращает всё, что нужно фронтенду: DEX-балл, дневную динамику скорингов, "
        "детализацию по продуктам (ES/AS/CS), инсайты (бизнес-логика скоринга), "
        "прогноз (OLS-регрессия), сценарии и рекомендации."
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
        summary = DashboardService.build_summary(
            batch.metrics,
            period=f"{start_date.isoformat()} — {end_date.isoformat()}"
        )
        return summary
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка при построении сводки дашборда: {str(e)}"
        )
