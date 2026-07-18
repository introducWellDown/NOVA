from fastapi import Query
from typing import List
from datetime import date


class FetchMetricsQuery:
    """Запрос для получения метрик с параметрами фильтрации."""

    def __init__(
        self,
        start_date: date = Query(...,
                                 description="Начало промежутка сбора метрик"),
        end_date: date = Query(...,
                               description="Конец промежутка сбора метрик"),
        products: List[str] = Query(
            default=[],
            max_length=100,
            description="Фильтр: Список продуктов по которым собираются данные"
        ),
        metrics: List[str] = Query(
            default=[],
            max_length=100,
            description="Фильтр: Список метрик по которым собираются данные"
        )
    ):
        self.start_date = start_date
        self.end_date = end_date
        self.products = products
        self.metrics = metrics
