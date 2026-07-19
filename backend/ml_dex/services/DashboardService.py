"""
Сервис для наполнения дашборда фронтенда.

Содержит:
- расчёт временных рядов DEX / Sub-Score по дням;
- прогноз DEX на основе модели градиентного бустинга CatBoost;
- ИИ-инсайты: неочевидные находки, которые агент Ouroboros обнаруживает
  в данных БД (аномалии, корреляции, скрытые паттерны);
- три сценария развития: деградация / стагнация / принятие мер;
- оценку потерянных средств бизнеса из-за цифрового трения;
- рекомендации, ранжированные по потенциальному приросту DEX.
"""
import json
import logging
from typing import Any, List, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ml_dex.models.metrics_models import Metric
from ml_dex.services.CalculatorServices import MetricsCalculator

logger = logging.getLogger(__name__)

SUB_SCORE_TITLES = {
    "ES": "Endpoint Score",
    "AS": "Application Score",
    "CS": "Collaboration Score",
}

# ---------------------------------------------------------------------- #
#  Финансовая модель потерь (цифровое трение -> потери бизнеса)
# ---------------------------------------------------------------------- #
# Допущения модели (типовые для оценки DEX-потерь в enterprise):
USERS_PER_PRODUCT = 1000          # активных сотрудников на продукт
HOURLY_RATE_RUB = 1200            # полная стоимость часа сотрудника, руб
# часов/мес теряется при DEX = 0 (полное трение)
MAX_FRICTION_HOURS_MONTH = 16


AI_INSIGHTS_SYSTEM_PROMPT = (
    "Ты — аналитик Digital Employee Experience (DEX). Тебе передают КОМПАКТНЫЕ АГРЕГАТЫ "
    "из базы метрик: скоринги продуктов, проблемные метрики (% достижения advance), недельную "
    "динамику DEX, предвычисленные аномальные дни, средний DEX по дням недели и прогноз.\n\n"
    "РАСШИФРОВКА АББРЕВИАТУР (используй ТОЛЬКО эти названия, никаких других): "
    "AS = Application Score (стабильность приложений: ошибки API 403/404/5xx, качество техподдержки приложений); "
    "ES = Endpoint Score (производительность устройств: CPU, RAM, диск, файл подкачки); "
    "CS = Collaboration Score (совместная работа: удовлетворённость пользователей, SLA, скорость решения инцидентов); "
    "DEX = интегральный Digital Employee Experience Score. "
    "ЗАПРЕЩЕНО расшифровывать AS/ES/CS иначе (НЕ Adoption, НЕ Client Satisfaction, НЕ Enablement и т.п.).\n\n"
    "Найди 3-5 НЕОЧЕВИДНЫХ закономерностей: скрытые корреляции, аномалии по датам, "
    "паттерны дней недели, расхождения продуктов, опережающие индикаторы. "
    "НЕ повторяй очевидное. Каждая находка опирается ТОЛЬКО на переданные числа: "
    "указывай конкретные значения, даты и продукты. Для каждой: короткий заголовок (title) "
    "и объяснение (detail) на 2-3 предложения с числами и гипотезой о причине.\n\n"
    "КРИТИЧНО — СКОРОСТЬ ОТВЕТА: отвечай СРАЗУ финальным JSON первым же сообщением. "
    "НЕ используй инструменты, НЕ пиши и НЕ запускай код, НЕ создавай файлы, "
    "НЕ проводи многошаговых рассуждений — все агрегаты уже вычислены за тебя. "
    "СТРОГО ЗАПРЕЩЕНЫ эмодзи и смайлики. Пиши на русском, по-деловому."
)


class AIInsight(BaseModel):
    title: str = Field(description="Короткий заголовок находки (без эмодзи)")
    detail: str = Field(
        description="Развёрнутое объяснение находки с конкретными числами, датами и гипотезой о причине (без эмодзи)")


class AIInsights(BaseModel):
    """Структурированный ответ агента со списком неочевидных находок."""
    insights: List[AIInsight] = Field(
        description="Список из 3-5 неочевидных аналитических находок в данных")


def _score(value_sum: float, limit_sum: float) -> Optional[float]:
    """Достижение в % = сумма набранных баллов / сумма лимитов * 100."""
    if limit_sum and limit_sum > 0:
        return round(value_sum / limit_sum * 100, 2)
    return None


def _quality(score: Optional[float]) -> str:
    if score is None:
        return "grey"
    if score < 45:
        return "red"
    if score < 80:
        return "yellow"
    return "green"


def _monthly_loss_rub(score: Optional[float], users: int = USERS_PER_PRODUCT) -> int:
    """Потери бизнеса в руб/мес при данном скоринге.

    Модель: доля потерянной продуктивности = (100 - score)/100,
    потери = users * HOURLY_RATE_RUB * MAX_FRICTION_HOURS_MONTH * доля.
    """
    if score is None:
        return 0
    friction = max(0.0, min(1.0, (100.0 - float(score)) / 100.0))
    return int(round(users * HOURLY_RATE_RUB * MAX_FRICTION_HOURS_MONTH * friction))


class DashboardService:

    # ------------------------------------------------------------------ #
    #  Подготовка данных
    # ------------------------------------------------------------------ #
    @staticmethod
    def prepare(records: List[Metric]) -> pd.DataFrame:
        """Обогащает записи (группы, sub_score, лимиты) и отбрасывает метрики без лимитов."""
        df = MetricsCalculator.enrich(records)
        df = df.dropna(subset=["limit"]).copy()
        df["date"] = pd.to_datetime(df["date"])
        return df

    # ------------------------------------------------------------------ #
    #  Временные ряды
    # ------------------------------------------------------------------ #
    @staticmethod
    def daily_series(df: pd.DataFrame) -> List[dict]:
        """
        Для каждой даты считает:
        - dex        = Σvalue / Σlimit * 100 (по всем метрикам)
        - technical  = то же самое (технический интегральный балл портфеля)
        - AS/CS/ES   = Σvalue / Σlimit * 100 внутри соответствующего sub_score
        """
        result = []
        for date, day_df in df.groupby(df["date"].dt.date):
            row = {
                "date": date.isoformat(),
                "dex": _score(day_df["value"].sum(), day_df["limit"].sum()),
            }
            row["technical"] = row["dex"]
            for sub in ("AS", "CS", "ES"):
                sub_df = day_df[day_df["sub_score"] == sub]
                row[sub.lower()] = _score(
                    sub_df["value"].sum(), sub_df["limit"].sum())
            result.append(row)
        result.sort(key=lambda r: r["date"])
        return result

    # ------------------------------------------------------------------ #
    #  Прогноз (CatBoost — градиентный бустинг на решающих деревьях)
    # ------------------------------------------------------------------ #
    @staticmethod
    def predict(history: List[dict], horizon_days: int = 7) -> dict:
        """
        Прогноз DEX моделью CatBoostRegressor.

        Признаки: порядковый номер дня (t), день недели (dow),
        скользящее среднее за 7 дней (ma7) — стандартный набор для
        краткосрочного прогнозирования временного ряда.

        Качество оценивается на отложенной выборке (последние 7 дней):
        R2_holdout -> уверенность = 50 + 45 * max(0, R2).
        Финальная модель обучается на всех данных, прогноз строится
        итеративно на horizon_days вперёд (ma7 обновляется прогнозами).
        """
        pairs = [(h["date"], h["dex"])
                 for h in history if h.get("dex") is not None]
        if len(pairs) < 14:
            last = pairs[-1][1] if pairs else None
            return {
                "value": last,
                "confidence": 50,
                "trend": "flat",
                "slope_per_day": 0.0,
                "horizon_days": horizon_days,
                "method": "CatBoostRegressor",
                "description": "Недостаточно данных (< 14 дней) для обучения модели CatBoost."
            }

        from catboost import CatBoostRegressor

        dates = pd.to_datetime([p[0] for p in pairs])
        y = np.array([p[1] for p in pairs], dtype=float)
        n = len(y)
        t = np.arange(n, dtype=float)
        dow = dates.dayofweek.to_numpy(dtype=float)
        ma7 = pd.Series(y).rolling(7, min_periods=1).mean().to_numpy()

        X = np.column_stack([t, dow, ma7])

        def make_model() -> "CatBoostRegressor":
            return CatBoostRegressor(
                iterations=300, depth=4, learning_rate=0.08,
                loss_function="RMSE", random_seed=42, verbose=0,
            )

        # --- Оценка качества на отложенной выборке (последние 7 дней) ---
        split = n - 7
        model_val = make_model()
        model_val.fit(X[:split], y[:split])
        y_pred_val = model_val.predict(X[split:])
        ss_res = float(((y[split:] - y_pred_val) ** 2).sum())
        ss_tot = float(((y[split:] - y[split:].mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
        r2 = max(0.0, min(1.0, r2))
        mae = float(np.abs(y[split:] - y_pred_val).mean())

        # --- Финальная модель на всех данных, итеративный прогноз ---
        model = make_model()
        model.fit(X, y)

        hist_vals = list(y)
        last_date = dates[-1]
        forecast_val = float(y[-1])
        for step in range(1, horizon_days + 1):
            f_date = last_date + pd.Timedelta(days=step)
            f_ma7 = float(np.mean(hist_vals[-7:]))
            f_X = np.array(
                [[n - 1 + step, float(f_date.dayofweek), f_ma7]])
            forecast_val = float(model.predict(f_X)[0])
            hist_vals.append(forecast_val)

        forecast = round(float(np.clip(forecast_val, 0, 100)), 1)

        delta = forecast - float(y[-1])
        slope = round(delta / horizon_days, 4)
        trend = "up" if slope > 0.03 else ("down" if slope < -0.03 else "flat")
        confidence = int(round(50 + 45 * r2))

        trend_word = {"up": "рост", "down": "снижение",
                      "flat": "стабильность"}[trend]
        description = (
            f"Прогноз построен моделью градиентного бустинга CatBoostRegressor "
            f"(300 деревьев, глубина 4) по {n} дневным значениям DEX. "
            f"Признаки: номер дня, день недели, скользящее среднее за 7 дней. "
            f"Качество на отложенной выборке (7 дней): R2 = {round(r2, 2)}, MAE = {round(mae, 2)} п. "
            f"Ожидается {trend_word}: через {horizon_days} дней DEX = {forecast} "
            f"({'+' if delta >= 0 else ''}{round(delta, 2)} п к текущему уровню)."
        )

        return {
            "value": forecast,
            "confidence": confidence,
            "trend": trend,
            "slope_per_day": slope,
            "r2": round(r2, 3),
            "mae": round(mae, 2),
            "horizon_days": horizon_days,
            "method": "CatBoostRegressor (gradient boosting)",
            "description": description
        }

    # ------------------------------------------------------------------ #
    #  ИИ-инсайты: неочевидные находки агента Ouroboros в данных БД
    # ------------------------------------------------------------------ #
    @staticmethod
    async def ai_insights(
        llm: Any, df: pd.DataFrame, history: List[dict], prediction: dict
    ) -> List[dict]:
        """
        Агент Ouroboros получает рассчитанные бизнес-логикой скоринги
        и дневную динамику из БД и ищет неочевидные закономерности:
        аномалии по датам, корреляции метрик, недельные паттерны,
        расхождения продуктов. Ответ — структурированный список находок.

        Для скорости агенту передаются только КОМПАКТНЫЕ агрегаты
        (несколько килобайт), а не сырые данные.
        """
        mean_df = MetricsCalculator.calculate_mean_metrics_value(df)
        base_sums = MetricsCalculator.calculate_base_sums(df)
        product_scores = MetricsCalculator.get_product_scores(base_sums)
        dex_df = MetricsCalculator.get_dex_score(base_sums)

        # Компактный материал для поиска аномалий (чтобы агент отвечал быстро):
        # 1) недельные агрегаты портфеля, 2) предвычисленные аномальные дни,
        # 3) средний DEX по дням недели, 4) недельные скоринги по продуктам.
        hist_df = pd.DataFrame(
            [h for h in history if h.get("dex") is not None])
        hist_df["date"] = pd.to_datetime(hist_df["date"])

        weekly = []
        for wk, g in hist_df.groupby(hist_df["date"].dt.to_period("W")):
            weekly.append({
                "week_start": str(wk.start_time.date()),
                "dex_mean": round(float(g["dex"].mean()), 2),
                "dex_min": round(float(g["dex"].min()), 2),
                "dex_max": round(float(g["dex"].max()), 2),
                "as": round(float(g["as"].mean()), 2) if g["as"].notna().any() else None,
                "es": round(float(g["es"].mean()), 2) if g["es"].notna().any() else None,
                "cs": round(float(g["cs"].mean()), 2) if g["cs"].notna().any() else None,
            })

        roll = hist_df["dex"].rolling(7, min_periods=3).mean()
        resid = hist_df["dex"] - roll
        std = float(resid.std()) or 1.0
        anomalies = [
            {"date": str(r["date"].date()), "dex": r["dex"],
             "deviation_from_7d_avg": round(float(dev), 2)}
            for (_, r), dev in zip(hist_df.iterrows(), resid)
            if pd.notna(dev) and abs(dev) > 2 * std
        ][:15]

        weekday_avg = {
            ["пн", "вт", "ср", "чт", "пт", "сб",
                "вс"][int(d)]: round(float(v), 2)
            for d, v in hist_df.groupby(hist_df["date"].dt.dayofweek)["dex"].mean().items()
        }

        # Метрики — только компактно: имя, продукт, % достижения, статус
        metrics_compact = [
            {"metric": m["metric"], "product": m["product"],
             "advance_pct": m["advance"], "status": m["quality"]}
            for _, m in mean_df.sort_values("advance").iterrows()
        ]

        context = {
            "dex_score": round(float(dex_df["Dex_score"].iloc[0]), 2),
            "product_scores": [
                {"product": p["product"], "tech_score": p["Tech_score"],
                 "status": p["quality"]}
                for _, p in product_scores.iterrows()
            ],
            "metrics": metrics_compact,
            "weekly_dex": weekly,
            "anomaly_days": anomalies,
            "weekday_avg_dex": weekday_avg,
            "forecast_7d": {
                "value": prediction.get("value"),
                "trend": prediction.get("trend"),
            },
        }

        structured_llm = llm.with_structured_output(AIInsights)
        messages = [
            AI_INSIGHTS_SYSTEM_PROMPT,
            json.dumps(context, ensure_ascii=False, default=str),
        ]

        result: AIInsights = await structured_llm.ainvoke(messages)
        if not result or not result.insights:
            raise RuntimeError("Агент вернул пустой список находок")

        insights = [
            {"title": i.title.strip(), "detail": i.detail.strip()}
            for i in result.insights
            if i.title.strip() and i.detail.strip()
        ]
        if not insights:
            raise RuntimeError("Агент вернул пустой список находок")

        logger.info(f"Ouroboros нашёл {len(insights)} инсайтов")
        return insights

    # ------------------------------------------------------------------ #
    #  Только инсайты (для отдельного асинхронного эндпоинта)
    # ------------------------------------------------------------------ #
    @classmethod
    async def insights_only(cls, llm: Any, records: List[Metric]) -> List[dict]:
        if not records:
            return [{"title": "Нет данных",
                     "detail": "Нет данных за выбранный период."}]
        df = cls.prepare(records)
        if df.empty:
            return [{"title": "Нет лимитов",
                     "detail": "Для метрик за период не настроены лимиты."}]
        history = cls.daily_series(df)
        prediction = cls.predict(history)
        return await cls.ai_insights(llm, df, history, prediction)

    # ------------------------------------------------------------------ #
    #  Потерянные средства (финансовая модель цифрового трения)
    # ------------------------------------------------------------------ #
    @staticmethod
    def losses(df: pd.DataFrame, dex_val: float) -> dict:
        base_sums = MetricsCalculator.calculate_base_sums(df)
        product_scores = MetricsCalculator.get_product_scores(base_sums)

        per_product = []
        total = 0
        for _, p in product_scores.iterrows():
            loss = _monthly_loss_rub(p["Tech_score"])
            total += loss
            per_product.append({
                "product": p["product"],
                "tech_score": p["Tech_score"],
                "loss_month_rub": loss,
            })
        per_product.sort(key=lambda x: -x["loss_month_rub"])

        n_products = max(1, len(per_product))
        return {
            "total_month_rub": total,
            "total_year_rub": total * 12,
            "per_product": per_product,
            "assumptions": {
                "users_per_product": USERS_PER_PRODUCT,
                "hourly_rate_rub": HOURLY_RATE_RUB,
                "max_friction_hours_month": MAX_FRICTION_HOURS_MONTH,
            },
            "description": (
                f"Модель: потери = пользователи ({USERS_PER_PRODUCT} на продукт) x стоимость часа "
                f"({HOURLY_RATE_RUB} руб) x потенциально теряемые часы ({MAX_FRICTION_HOURS_MONTH} ч/мес) "
                f"x долю цифрового трения (100 - Technical Score)/100. "
                f"Итого по портфелю из {n_products} продуктов: {total:,} руб/мес.".replace(
                    ",", " ")
            ),
        }

    # ------------------------------------------------------------------ #
    #  Три сценария развития: деградация / стагнация / принятие мер
    # ------------------------------------------------------------------ #
    @staticmethod
    def scenarios(df: pd.DataFrame, prediction: dict, current_dex: float) -> dict:
        mean_df = MetricsCalculator.calculate_mean_metrics_value(df)
        total_limit = float(mean_df["limit"].sum())
        total_value = float(mean_df["value"].sum())
        problem = mean_df[mean_df["quality"].isin(["red", "yellow"])]
        n_products = max(1, df["product"].nunique())
        users_total = USERS_PER_PRODUCT * n_products

        def portfolio_loss(dex: float) -> int:
            return _monthly_loss_rub(dex, users=users_total)

        # --- 1. Деградация: проблемные метрики теряют ещё 15% значения,
        #        плюс учитывается отрицательный тренд модели ---
        degraded_value = total_value
        if not problem.empty:
            degraded_value -= float(problem["value"].sum()) * 0.15
        dex_decline = _score(degraded_value, total_limit) or current_dex
        slope = float(prediction.get("slope_per_day") or 0.0)
        dex_decline = round(
            float(np.clip(dex_decline + min(slope, 0.0) * 30, 0, 100)), 1)
        loss_decline = portfolio_loss(dex_decline)

        decline_points = [
            f"DEX опускается до {dex_decline} баллов за 30 дней",
            f"Проблемных метрик в жёлто-красной зоне: {len(problem)}, их деградация ускоряется",
        ]
        for _, m in problem.sort_values("advance").head(3).iterrows():
            decline_points.append(
                f"«{m['metric']}» ({m['product']}) падает ниже текущих {m['advance']}% от цели")
        decline_points.append(
            f"Потери бизнеса растут до {loss_decline:,} руб/мес".replace(",", " "))

        # --- 2. Стагнация: метрики остаются на текущем уровне ---
        dex_flat = round(current_dex, 1)
        loss_flat = portfolio_loss(dex_flat)
        flat_points = [
            f"DEX сохраняется на уровне {dex_flat} баллов",
            f"Проблемные метрики ({len(problem)}) продолжают создавать цифровое трение",
            f"Бизнес стабильно теряет {loss_flat:,} руб/мес ({loss_flat * 12:,} руб/год)".replace(
                ",", " "),
        ]
        for _, m in problem.sort_values("advance").head(2).iterrows():
            flat_points.append(
                f"«{m['metric']}» ({m['product']}) остаётся на {m['advance']}% от цели")

        # --- 3. Принятие мер: проблемные метрики доводятся до лимита ---
        potential_gain = 0.0
        if total_limit > 0 and not problem.empty:
            potential_gain = float(
                (problem["limit"] - problem["value"]).clip(lower=0).sum()
            ) / total_limit * 100
        dex_action = round(min(100.0, current_dex + potential_gain), 1)
        loss_action = portfolio_loss(dex_action)
        savings = loss_flat - loss_action

        action_points = [
            f"DEX вырастает до {dex_action} баллов (+{round(potential_gain, 1)} п)",
        ]
        for _, m in problem.sort_values("advance").head(3).iterrows():
            gain = 0.0
            if total_limit > 0:
                gain = round(
                    float(max(m["limit"] - m["value"], 0)) / total_limit * 100, 1)
            action_points.append(
                f"Доведение «{m['metric']}» ({m['product']}) до лимита даёт +{gain} п к DEX")
        action_points.append(
            f"Экономия {savings:,} руб/мес против стагнации".replace(",", " "))
        if problem.empty:
            action_points = [
                "Все метрики в зелёной зоне — фокус на удержании текущего уровня качества"]

        return {
            "decline": {
                "title": "Если метрики пойдут вниз",
                "description": (
                    "Модель: проблемные (жёлто-красные) метрики теряют ещё 15% значения, "
                    f"плюс отрицательная составляющая тренда CatBoost ({round(min(slope, 0.0), 3)} п/день) за 30 дней."
                ),
                "dex_in_30d": dex_decline,
                "loss_month_rub": loss_decline,
                "points": decline_points,
                "impact": f"DEX {dex_decline} баллов, потери {loss_decline:,} руб/мес".replace(",", " "),
            },
            "stagnation": {
                "title": "Если останутся на том же уровне",
                "description": (
                    "Модель: значения всех метрик фиксируются на текущем уровне; "
                    "цифровое трение и связанные с ним потери сохраняются."
                ),
                "dex_in_30d": dex_flat,
                "loss_month_rub": loss_flat,
                "points": flat_points,
                "impact": f"DEX {dex_flat} баллов, потери {loss_flat:,} руб/мес".replace(",", " "),
            },
            "improvement": {
                "title": "Если применить меры по улучшению",
                "description": (
                    "Модель: прирост = сумма (лимит - значение) проблемных метрик / сумма лимитов x 100. "
                    "Проблемные метрики доводятся до лимита за счёт устранения причин отставания."
                ),
                "dex_in_30d": dex_action,
                "loss_month_rub": loss_action,
                "savings_month_rub": savings,
                "points": action_points,
                "impact": f"DEX {dex_action} баллов, экономия {savings:,} руб/мес".replace(",", " "),
            },
        }

    # ------------------------------------------------------------------ #
    #  Рекомендации (ранжированы по потенциальному приросту DEX)
    # ------------------------------------------------------------------ #
    @staticmethod
    def recommendations(df: pd.DataFrame) -> List[dict]:
        mean_df = MetricsCalculator.calculate_mean_metrics_value(df)
        total_limit = float(mean_df["limit"].sum())

        candidates = mean_df[mean_df["advance"] < 100].copy()
        if total_limit > 0:
            candidates["gain"] = (
                candidates["limit"] - candidates["value"]).clip(lower=0) / total_limit * 100
        else:
            candidates["gain"] = 0.0
        candidates = candidates.sort_values("gain", ascending=False).head(5)

        group_actions = {
            "Ошибки API": "Провести аудит API: разобрать топ ошибок, добавить ретраи и мониторинг эндпоинтов",
            "Техническая поддержка приложения (Service desc)": "Оптимизировать процессы поддержки: SLA, маршрутизация инцидентов, база знаний",
            "Производительность устройства (Device performance)": "Оптимизировать потребление ресурсов: профилирование CPU/RAM, обновление драйверов",
        }

        recs = []
        for _, m in candidates.iterrows():
            priority = "high" if m["quality"] == "red" else (
                "medium" if m["quality"] == "yellow" else "low")
            action = group_actions.get(
                m["group_of_metric"],
                "Проанализировать метрику и устранить причины отставания"
            )
            recs.append({
                "priority": priority,
                "title": f"«{m['metric']}» — {m['product']}",
                "description": (
                    f"{action}. Текущее достижение {m['advance']}% "
                    f"({m['value']} из {m['limit']} баллов)."
                ),
                "impact": f"+{round(m['gain'], 1)} п к DEX",
                "timeframe": "1-2 недели" if priority == "high" else "2-4 недели"
            })
        return recs

    # ------------------------------------------------------------------ #
    #  Продукты (карточки и детализация)
    # ------------------------------------------------------------------ #
    @staticmethod
    def products_details(df: pd.DataFrame) -> List[dict]:
        mean_df = MetricsCalculator.calculate_mean_metrics_value(df)
        base_sums = MetricsCalculator.calculate_base_sums(df)
        product_scores = MetricsCalculator.get_product_scores(base_sums)
        sub_scores = MetricsCalculator.get_sub_scores(base_sums)

        result = []
        for _, p in product_scores.iterrows():
            name = p["product"]
            p_subs = sub_scores[sub_scores["product"] == name]
            subs_map = {
                row["sub_score"]: {
                    "score": row["Sub_Score"], "quality": row["quality"]}
                for _, row in p_subs.iterrows()
            }
            metrics_map = {"ES": [], "AS": [], "CS": []}
            p_metrics = mean_df[mean_df["product"] == name]
            for _, m in p_metrics.iterrows():
                sub = m["sub_score"]
                if sub in metrics_map:
                    metrics_map[sub].append({
                        "name": m["metric"],
                        "value": m["value"],
                        "limit": m["limit"],
                        "advance": m["advance"],
                        "quality": m["quality"],
                    })
            result.append({
                "name": name,
                "technical_score": p["Tech_score"],
                "quality": p["quality"],
                "loss_month_rub": _monthly_loss_rub(p["Tech_score"]),
                "sub_scores": subs_map,
                "metrics": metrics_map,
            })
        return result

    # ------------------------------------------------------------------ #
    #  Полная сводка для дашборда
    # ------------------------------------------------------------------ #
    @classmethod
    async def build_summary(cls, records: List[Metric], period: str) -> dict:
        """Сводка без ИИ-инсайтов: считается мгновенно и не зависит от Ouroboros.

        Инсайты загружаются фронтендом отдельно через /dashboard/insights.
        """
        empty = {
            "period": period,
            "dex_score": None,
            "quality": "grey",
            "history": [],
            "products": [],
            "prediction": {"value": None, "confidence": 0, "trend": "flat", "description": "Нет данных."},
            "scenarios": None,
            "losses": None,
            "recommendations": [],
        }
        if not records:
            return empty

        df = cls.prepare(records)
        if df.empty:
            return empty

        base_sums = MetricsCalculator.calculate_base_sums(df)
        dex_df = MetricsCalculator.get_dex_score(base_sums)
        dex_val = float(dex_df["Dex_score"].iloc[0])
        dex_quality = dex_df["quality"].iloc[0]

        history = cls.daily_series(df)
        prediction = cls.predict(history)

        scenarios = cls.scenarios(df, prediction, dex_val)
        losses = cls.losses(df, dex_val)
        recommendations = cls.recommendations(df)
        products = cls.products_details(df)

        return {
            "period": period,
            "dex_score": dex_val,
            "quality": dex_quality,
            "history": history,
            "products": products,
            "prediction": prediction,
            "scenarios": scenarios,
            "losses": losses,
            "recommendations": recommendations,
        }
