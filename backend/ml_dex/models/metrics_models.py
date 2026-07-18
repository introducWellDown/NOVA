from pydantic import BaseModel, Field
from typing import List
import datetime


class Metric(BaseModel):
    """Модель метрики, представляющая одну запись метрики.

     Attributes:
         date (datetime.date): Дата метрики.
         product (str): Название продукта.
         metric (str): Название метрики.
         value (float): Нормализованное значение метрики.
     """
    date: datetime.date = Field(...,
                                description="Дата в формате YYYY-MM-DD")
    product: str = Field(..., min_length=3,
                         max_length=30, description="Название продукта")
    metric: str = Field(..., min_length=3,
                        max_length=100, description="Название метрики")
    value: float = Field(..., ge=0,
                         description="Нормализованное значение метрики с весом")


class MetricBatch(BaseModel):
    """Модель, представляющая пакет метрик.

     Attributes:
         metrics (List[Metric]): Список объектов Metric.
     """
    metrics: List[Metric] = Field(..., max_length=10000,
                                  description="Набор метрик")


class EnrichMetric(Metric):
    group_of_metric: str
    sub_score: str
    limit: int
