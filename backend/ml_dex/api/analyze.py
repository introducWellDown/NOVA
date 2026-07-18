from typing import Any, List
from fastapi import APIRouter, Depends, HTTPException, status
from typing_extensions import Annotated
from ml_dex.dependens.dependens import get_metric_repo, verify_basic_auth, get_llm, get_fetch_query
from ml_dex.repositorys.MetricsRepository import MetricsRepository
from ml_dex.models.AnalyzeService_models import FetchAnalyzeQuery
from ml_dex.services.AnalyzeService import AnalysisService

router = APIRouter(
    prefix="/analyze",
    tags=["Analyze"],
    dependencies=[Depends(verify_basic_auth)]
)


@router.get(
    "/gigachat_analyze",
    response_model=None,
    summary="Получить ИИ-аналитику по продукту",
    description="Анализирует метрики продукта за указанный период с помощью GigaChat. "
                "Возвращает структурированный результат с дайджестом, выводами и рекомендациями.",
    response_description="Структурированный результат анализа метрик"
)
async def get_analyse(
    query: Annotated[FetchAnalyzeQuery, Depends(get_fetch_query)],
    repo: Annotated[MetricsRepository, Depends(get_metric_repo)],
    llm: Annotated[Any, Depends(get_llm)],
    structured: bool = False,
):
    """
    Эндпоинт для получения ИИ-анализа метрик DEX по продукту.

    Анализирует метрики за указанный период, вычисляет агрегированные показатели
    и генерирует структурированный отчет с помощью GigaChat.

    **Возвращает:**
    - digest: Краткий дайджест ситуации
    - summary: Сводка или краткое резюме
    - score: Итоговый балл или числовая оценка
    - metrics: Ключевые показатели
    - analysis: Детальный анализ и выводы
    - recommendations: Список конкретных рекомендаций
    """
    try:
        # Запускаем анализ метрик
        math_analyze = await AnalysisService.run_analysis(
            repo=repo,
            query=query
        )

        # Запускаем ИИ-анализ
        result = await AnalysisService.run_giga_analysis(math_analyze, llm, parse_json=structured)
        if result is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="GigaChat вернул пустой результат"
            )
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка при получении ИИ-анализа: {str(e)}"
        )
