"""
Скрипт наполнения SQLite-базы тестовыми данными.

Генерирует ежедневные метрики за последние 3 месяца (90 дней)
для двух продуктов: «Продукт 1» и «Продукт 2».

Значения генерируются реалистично:
value = limit * achievement, где
achievement = base + trend * (t / days) + weekly_seasonality + noise

- «Продукт 1»  — стабильно хороший продукт с восходящим трендом (зелёная зона);
- «Продукт 2»  — проблемный продукт с нисходящим трендом (жёлто-красная зона),
  особенно по ошибкам API — чтобы инсайты и рекомендации были содержательными.

Запуск:  python seed_data.py
"""
import math
import random
import sqlite3
from datetime import date, timedelta

from ml_dex.repositorys.MetricsRepository import DB_PATH, init_db, get_connection

DAYS = 90
SEED = 42

# metric -> (limit, base_achievement, trend_over_period)
PRODUCTS = {
    "Продукт 1": {
        # Endpoint Score (device performance)
        "Использование ЦП": (64, 0.86, 0.05),
        "Использование RAM памяти": (64, 0.83, 0.04),
        "Размер файла подкачки": (64, 0.88, 0.03),
        "Длина очереди диска": (64, 0.85, 0.04),
        # Application Score (API errors)
        "403": (64, 0.90, 0.02),
        "404": (64, 0.87, 0.03),
        "Server Errors (5xx)": (64, 0.84, 0.05),
        "Остальные ошибки api": (64, 0.86, 0.02),
        # Application Score (service desk)
        "Удовлетворённость пользователей после решения инцидента": (76, 0.85, 0.04),
        "Среднее время устранения инцидента за определенный период времени": (76, 0.82, 0.05),
        "Процент решений при первом назначении за определенный период времени": (76, 0.80, 0.06),
        "Процент повторно открытых инцидентов за определенный период времени (Возвраты)": (76, 0.84, 0.03),
        "Процент инцидентов, нарушивших SLA": (76, 0.83, 0.04),
    },
    "Продукт 2": {
        # Endpoint Score (device performance)
        "Использование ЦП": (64, 0.62, -0.06),
        "Использование RAM памяти": (64, 0.58, -0.05),
        "Размер файла подкачки": (64, 0.66, -0.04),
        "Длина очереди диска": (64, 0.60, -0.07),
        # Application Score (API errors) — заметно проблемная зона
        "403": (64, 0.55, -0.05),
        "404": (64, 0.50, -0.08),
        "Server Errors (5xx)": (64, 0.40, -0.10),
        "Остальные ошибки api": (64, 0.52, -0.06),
        # Collaboration Score (для Продукт 2 service desk маппится в CS)
        "Удовлетворённость пользователей после решения инцидента": (76, 0.68, -0.05),
        "Среднее время устранения инцидента за определенный период времени": (76, 0.63, -0.06),
        "Процент решений при первом назначении за определенный период времени": (76, 0.60, -0.07),
        "Процент повторно открытых инцидентов за определенный период времени (Возвраты)": (76, 0.66, -0.04),
        "Процент инцидентов, нарушивших SLA": (76, 0.58, -0.08),
    },
}


def generate_rows() -> list[tuple]:
    rng = random.Random(SEED)
    rows = []
    end = date.today()
    start = end - timedelta(days=DAYS - 1)

    for product, metrics in PRODUCTS.items():
        for metric, (limit, base, trend) in metrics.items():
            for i in range(DAYS):
                d = start + timedelta(days=i)
                progress = i / (DAYS - 1)
                # Недельная сезонность (провалы производительности в середине недели)
                seasonality = 0.02 * math.sin(2 * math.pi * i / 7)
                noise = rng.gauss(0, 0.025)
                achievement = base + trend * progress + seasonality + noise
                achievement = max(0.0, min(1.0, achievement))
                value = round(limit * achievement, 2)
                rows.append((d.isoformat(), product, metric, value))
    return rows


def main():
    init_db()
    rows = generate_rows()

    query = """
        INSERT INTO metrics (date, product, metric, value)
        VALUES (?, ?, ?, ?)
        ON CONFLICT (date, product, metric) DO UPDATE SET value = excluded.value
    """
    with get_connection() as conn:
        conn.executemany(query, rows)
        conn.commit()
        total = conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
        products = [r[0] for r in conn.execute(
            "SELECT DISTINCT product FROM metrics").fetchall()]
        dates = conn.execute(
            "SELECT MIN(date), MAX(date) FROM metrics").fetchone()

    print(f"БД: {DB_PATH}")
    print(f"Загружено строк: {len(rows)}")
    print(f"Всего строк в таблице metrics: {total}")
    print(f"Продукты: {products}")
    print(f"Период: {dates[0]} — {dates[1]}")


if __name__ == "__main__":
    main()
