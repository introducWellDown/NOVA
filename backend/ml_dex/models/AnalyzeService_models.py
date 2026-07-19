from typing import List, Optional
from typing import Optional, List
from fastapi import Query
from typing import List, Annotated, Optional
from datetime import date
from pydantic import BaseModel, Field


class FetchAnalyzeQuery(BaseModel):
    """Запрос для получения метрик с параметрами фильтрации."""
    start_date: date = Query(..., description="Начало периода (YYYY-MM-DD)"),
    end_date: date = Query(..., description="Конец периода (YYYY-MM-DD)"),
    products: List[str] = Query(default=[], description="Список продуктов")

    class Config:
        arbitrary_types_allowed = True


# class MetricsAnalysisResult(BaseModel):
#     """Структурированный результат анализа метрик DEX в формате JSON."""

#     digest: str = Field(
#         description="Краткий дайджест: список продуктов через запятую"
#     )
#     period: str = Field(
#         description="Период анализа в формате 'ГГГГ-ММ-ДД — ГГГГ-ММ-ДД'"
#     )
#     score: float = Field(
#         description="Итоговый числовой балл DEX (например, 72.75)"
#     )
#     summary: str = Field(
#         description="Краткое резюме: уровень DEX, цвет светофора, аутсайдер и лидер"
#     )

#     # Разбиваем таблицы на отдельные поля, чтобы LLM гарантированно их сгенерировала
#     top_level_metrics_table: str = Field(
#         description="Markdown-таблица 'Состояние метрик верхнего уровня'"
#     )
#     metric_groups_table: str = Field(
#         description="Markdown-таблица 'Группы метрик'. ВАЖНО: включи ВСЕ строки из данных!"
#     )
#     worst_metrics_table: str = Field(
#         description="Markdown-таблица 'ТОП-5 с наихудшим качеством'"
#     )
#     best_metrics_table: str = Field(
#         description="Markdown-таблица 'ТОП-5 с наилучшим качеством'"
#     )

#     analysis: str = Field(
#         description="Детальный анализ и выводы"
#     )


# 1. Описываем структуру строки для каждой таблицы


class TopLevelMetricRow(BaseModel):
    level: str = Field(
        description="Уровень: 'Верхнего уровня' или 'Входящего уровня'")
    metric_name: str = Field(
        description="Название: 'Technical score', 'Application Score' или 'Collaboration Score'")
    green_count: int = Field(description="Количество зеленых статусов")
    yellow_count: int = Field(description="Количество желтых статусов")
    red_count: int = Field(description="Количество красных статусов")
    worst_product: str = Field(
        description="Худший продукт с баллом, например 'Сбербраузер (71.11)' или '—'")
    best_product: str = Field(
        description="Лучший продукт с баллом, например 'Продукт 1 (74.32)' или '—'")


class MetricGroupRow(BaseModel):
    product: str = Field(description="Название продукта")
    group_name: str = Field(description="Название группы метрик")
    group_score: float = Field(description="Числовое значение Group_Score")
    status: str = Field(description="Эмодзи статуса: 🟢, 🟡 или 🔴")


class KeyMetricRow(BaseModel):
    product: str
    metric_name: str
    value: float
    limit: float
    achievement: float
    status: str = Field(description="Эмодзи статуса: 🟢, 🟡 или 🔴")


# 2. Главная модель ответа
class MetricsAnalysisResult(BaseModel):
    """Структурированный JSON-ответ с аналитикой DEX."""

    digest: str = Field(
        description="Краткий дайджест: список продуктов через запятую")
    period: str = Field(
        description="Период анализа в формате 'ГГГГ-ММ-ДД — ГГГГ-ММ-ДД'")
    score: float = Field(description="Итоговый числовой балл DEX")
    summary: str = Field(
        description="Краткое резюме")

    top_level_metrics: Optional[List[TopLevelMetricRow]] = Field(
        default=None,
        description="Список метрик верхнего уровня. Заполни ТОЛЬКО если анализируется НЕСКОЛЬКО продуктов. Для одного продукта оставь null или пустой список."
    )
    metric_groups: List[MetricGroupRow] = Field(
        description="Список объектов групп метрик. ВАЖНО: включи ВСЕ строки из исходных данных, не пропускай ни одного продукта!"
    )
    worst_metrics: List[KeyMetricRow] = Field(
        description="Список ТОП-5 метрик с наихудшим качеством."
    )
    best_metrics: List[KeyMetricRow] = Field(
        description="Список ТОП-5 метрик с наилучшим качеством."
    )

    analysis: str = Field(
        description="Абзац с глубоким анализом проблем без рекомендаций")
