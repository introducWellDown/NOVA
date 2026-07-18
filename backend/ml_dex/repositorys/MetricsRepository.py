import asyncio
import logging
import sqlite3
from pathlib import Path
from typing import List, Optional

from ml_dex.models.metrics_models import MetricBatch, Metric
from ml_dex.models.MetricsRepository_models import FetchMetricsQuery

logger = logging.getLogger(__name__)

# Файл БД лежит рядом с main.py (в папке backend/)
DB_PATH = Path(__file__).resolve().parents[2] / "dex_metrics.db"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS metrics (
    date    TEXT NOT NULL,
    product TEXT NOT NULL,
    metric  TEXT NOT NULL,
    value   REAL NOT NULL,
    PRIMARY KEY (date, product, metric)
);
"""


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Создаёт подключение к SQLite с row_factory для доступа по имени столбца."""
    conn = sqlite3.connect(str(db_path or DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Создаёт таблицу metrics, если её ещё нет."""
    with get_connection(db_path) as conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.commit()
    logger.info(f"SQLite БД инициализирована: {db_path or DB_PATH}")


class MetricsRepository:
    """
    Репозиторий для работы с метриками в базе данных SQLite.
    Предоставляет методы для получения уникальных значений столбцов,
    добавления и получения метрик.
    """

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DB_PATH

    # Метод инициализации репозитория
    @classmethod
    async def create(cls, db_path: Optional[Path] = None) -> "MetricsRepository":
        repo = cls(db_path)
        await asyncio.to_thread(init_db, repo.db_path)
        return repo

    # ---------- Внутренние синхронные методы (выполняются в threadpool) ----------

    def _fetch_distinct_sync(self, column_name: str) -> List[str]:
        if column_name not in ("product", "metric", "date"):
            raise ValueError(f"Column '{column_name}' is not allowed")
        query = f"SELECT DISTINCT {column_name} FROM metrics ORDER BY {column_name};"
        with get_connection(self.db_path) as conn:
            rows = conn.execute(query).fetchall()
        return [row[column_name] for row in rows]

    def _add_multiple_sync(self, batch: MetricBatch) -> int:
        query = """
            INSERT INTO metrics (date, product, metric, value)
            VALUES (?, ?, ?, ?)
            ON CONFLICT (date, product, metric) DO UPDATE SET value = excluded.value
        """
        args = [
            (m.date.isoformat(), m.product, m.metric, m.value)
            for m in batch.metrics
        ]
        with get_connection(self.db_path) as conn:
            conn.executemany(query, args)
            conn.commit()
        return len(args)

    def _fetch_metrics_sync(self, query_params: FetchMetricsQuery) -> List[dict]:
        query = """
            SELECT date, product, metric, value
            FROM metrics
            WHERE date BETWEEN ? AND ?
        """
        args: list = [
            query_params.start_date.isoformat(),
            query_params.end_date.isoformat(),
        ]

        if query_params.products:
            placeholders = ", ".join("?" for _ in query_params.products)
            query += f" AND product IN ({placeholders})"
            args.extend(query_params.products)

        if query_params.metrics:
            placeholders = ", ".join("?" for _ in query_params.metrics)
            query += f" AND metric IN ({placeholders})"
            args.extend(query_params.metrics)

        query += " ORDER BY date, metric"

        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, args).fetchall()
        return [dict(row) for row in rows]

    # ---------- Публичный асинхронный API (сигнатуры сохранены) ----------

    async def fetch_distinct_product_values(self) -> List[str]:
        return await asyncio.to_thread(self._fetch_distinct_sync, "product")

    async def fetch_distinct_metric_values(self) -> List[str]:
        return await asyncio.to_thread(self._fetch_distinct_sync, "metric")

    async def add_multiple(self, batch: MetricBatch):
        if not batch.metrics:
            logger.warning("Попытка записи пустого набора метрик")
            return
        logger.info(f"Старт записи метрик (размер: {len(batch.metrics)})")
        try:
            count = await asyncio.to_thread(self._add_multiple_sync, batch)
            logger.info(f"Успешная запись {count} записей в metrics")
        except sqlite3.Error as e:
            logger.error(f"Ошибка при записи метрик в таблицу metrics | {e}")
            raise
        except Exception as e:
            logger.error(f"Непредвиденная ошибка при записи метрик в БД | {e}")
            raise

    async def fetch_metrics(self, query_params: FetchMetricsQuery) -> MetricBatch:
        logger.info(
            f"Старт сбора метрик | products={query_params.products}, "
            f"metrics={query_params.metrics}"
        )
        try:
            rows = await asyncio.to_thread(self._fetch_metrics_sync, query_params)
        except sqlite3.Error as e:
            logger.error(f"Ошибка при сборе значений из metrics | {e}")
            raise
        except Exception as e:
            logger.error(
                f"Непредвиденная ошибка при сборе значений из metrics | {e}")
            raise

        answer = MetricBatch(metrics=[Metric(**row) for row in rows])
        logger.info(f"Успешно собрано {len(answer.metrics)} записей")
        return answer

    async def health_check(self) -> bool:
        """Проверка доступности БД."""
        def _check() -> bool:
            with get_connection(self.db_path) as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        return await asyncio.to_thread(_check)
