"""
Сервис для наполнения дашборда фронтенда.

Содержит:
- расчёт временных рядов DEX / Sub-Score по дням;
- математически обоснованный прогноз (метод наименьших квадратов, OLS);
- rule-based инсайты, основанные на бизнес-логике MetricsCalculator;
- сценарии "с мерами / без мер" (пересчёт DEX по фактическим данным);
- рекомендации, ранжированные по потенциальному приросту DEX.
"""
import logging
from typing import List, Optional

import numpy as np
import pandas as pd

from ml_dex.models.metrics_models import Metric
from ml_dex.services.CalculatorServices import MetricsCalculator

logger = logging.getLogger(__name__)

SUB_SCORE_TITLES = {
    "ES": "Endpoint Score",
    "AS": "Application Score",
    "CS": "Collaboration Score",
}

QUALITY_EMOJI = {"green": "🟢", "yellow": "🟡", "red": "🔴", "grey": "⚪"}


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
    #  Прогноз (OLS — метод наименьших квадратов)
    # ------------------------------------------------------------------ #
    @staticmethod
    def predict(history: List[dict], horizon_days: int = 7) -> dict:
        """
        Линейная регрессия y = a + b*t по дневному ряду DEX.

        b (наклон)   = cov(t, y) / var(t)
        a (сдвиг)    = mean(y) - b * mean(t)
        Прогноз      = a + b * (t_last + horizon)
        Уверенность  = на основе R² (доля объяснённой дисперсии): 50 + 45*R²
        """
        ys = [h["dex"] for h in history if h.get("dex") is not None]
        if len(ys) < 3:
            return {
                "value": ys[-1] if ys else None,
                "confidence": 50,
                "trend": "flat",
                "slope_per_day": 0.0,
                "horizon_days": horizon_days,
                "method": "OLS linear regression",
                "description": "Недостаточно данных для построения регрессии."
            }

        y = np.array(ys, dtype=float)
        t = np.arange(len(y), dtype=float)

        b = float(np.cov(t, y, bias=True)[0, 1] / np.var(t))
        a = float(y.mean() - b * t.mean())

        y_fit = a + b * t
        ss_res = float(((y - y_fit) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        r2 = max(0.0, min(1.0, r2))

        forecast = a + b * (len(y) - 1 + horizon_days)
        forecast = round(float(np.clip(forecast, 0, 100)), 1)

        confidence = int(round(50 + 45 * r2))
        trend = "up" if b > 0.03 else ("down" if b < -0.03 else "flat")

        weekly_delta = round(b * 7, 2)
        trend_word = {"up": "рост", "down": "снижение",
                      "flat": "стабильность"}[trend]
        description = (
            f"Прогноз построен методом наименьших квадратов (OLS) по {len(y)} дневным значениям DEX. "
            f"Наклон тренда: {round(b, 3)} п/день ({'+' if weekly_delta >= 0 else ''}{weekly_delta} п/нед). "
            f"Ожидается {trend_word}: через {horizon_days} дней DEX ≈ {forecast}. "
            f"Качество модели R² = {round(r2, 2)}."
        )

        return {
            "value": forecast,
            "confidence": confidence,
            "trend": trend,
            "slope_per_day": round(b, 4),
            "r2": round(r2, 3),
            "horizon_days": horizon_days,
            "method": "OLS linear regression",
            "description": description
        }

    # ------------------------------------------------------------------ #
    #  Инсайты (бизнес-логика на основе рассчитанных скорингов)
    # ------------------------------------------------------------------ #
    @staticmethod
    def insights(df: pd.DataFrame, prediction: dict) -> List[str]:
        insights: List[str] = []

        mean_df = MetricsCalculator.calculate_mean_metrics_value(df)
        base_sums = MetricsCalculator.calculate_base_sums(df)
        product_scores = MetricsCalculator.get_product_scores(base_sums)
        sub_scores = MetricsCalculator.get_sub_scores(base_sums)
        dex_df = MetricsCalculator.get_dex_score(base_sums)

        dex_val = float(dex_df["Dex_score"].iloc[0])
        dex_q = dex_df["quality"].iloc[0]
        insights.append(
            f"{QUALITY_EMOJI.get(dex_q, '')} Интегральный DEX-балл портфеля: {dex_val} из 100 "
            f"({'высокий уровень' if dex_q == 'green' else 'средний уровень — есть зоны развития' if dex_q == 'yellow' else 'низкий уровень — требуются меры'})."
        )

        # Лидер и аутсайдер среди продуктов
        if len(product_scores) > 1:
            best = product_scores.loc[product_scores["Tech_score"].idxmax()]
            worst = product_scores.loc[product_scores["Tech_score"].idxmin()]
            if best["product"] != worst["product"]:
                insights.append(
                    f"Лидер портфеля — «{best['product']}» (Tech Score {best['Tech_score']}), "
                    f"аутсайдер — «{worst['product']}» ({worst['Tech_score']}): "
                    f"разрыв {round(best['Tech_score'] - worst['Tech_score'], 1)} п. "
                    f"именно «{worst['product']}» сильнее всего тянет общий DEX вниз."
                )

        # Проблемные sub-score
        bad_subs = sub_scores[sub_scores["quality"].isin(["red", "yellow"])]
        for _, row in bad_subs.iterrows():
            title = SUB_SCORE_TITLES.get(row["sub_score"], row["sub_score"])
            insights.append(
                f"{QUALITY_EMOJI.get(row['quality'], '')} {title} продукта «{row['product']}» — "
                f"{row['Sub_Score']}%: зона {'критического внимания' if row['quality'] == 'red' else 'развития'}."
            )

        # Худшие метрики
        worst_metrics = mean_df[mean_df["quality"].isin(
            ["red", "yellow"])].sort_values("advance").head(3)
        for _, m in worst_metrics.iterrows():
            insights.append(
                f"{QUALITY_EMOJI.get(m['quality'], '')} «{m['metric']}» ({m['product']}): "
                f"{m['value']} из {m['limit']} баллов — достижение {m['advance']}%. "
                f"Это основной источник цифрового трения для пользователей."
            )

        # Лучшая метрика
        best_metric = mean_df.iloc[0] if not mean_df.empty else None
        if best_metric is not None and best_metric["quality"] == "green":
            insights.append(
                f"🟢 Сильная сторона: «{best_metric['metric']}» ({best_metric['product']}) — "
                f"достижение {best_metric['advance']}%."
            )

        # Тренд из прогноза
        if prediction.get("trend") == "down":
            insights.append(
                f"📉 Регрессионный анализ фиксирует нисходящий тренд "
                f"({prediction['slope_per_day']} п/день): без вмешательства DEX продолжит снижаться."
            )
        elif prediction.get("trend") == "up":
            insights.append(
                f"📈 Динамика положительная ({prediction['slope_per_day']} п/день): "
                f"проведённые улучшения дают эффект."
            )

        return insights

    # ------------------------------------------------------------------ #
    #  Сценарии "без мер / с мерами" (пересчёт по фактическим данным)
    # ------------------------------------------------------------------ #
    @staticmethod
    def scenarios(df: pd.DataFrame, prediction: dict, current_dex: float) -> dict:
        mean_df = MetricsCalculator.calculate_mean_metrics_value(df)
        total_limit = float(mean_df["limit"].sum())

        problem = mean_df[mean_df["quality"].isin(["red", "yellow"])]

        # --- Сценарий "с мерами": проблемные метрики доведены до лимита ---
        potential_gain = 0.0
        if total_limit > 0 and not problem.empty:
            potential_gain = float(
                (problem["limit"] - problem["value"]).clip(lower=0).sum()
            ) / total_limit * 100
        dex_with_action = round(min(100.0, current_dex + potential_gain), 1)

        # --- Сценарий "без мер": экстраполяция тренда OLS на 30 дней ---
        slope = prediction.get("slope_per_day", 0.0) or 0.0
        # Если тренд положительный, консервативно считаем стагнацию (slope=0):
        proj_slope = min(slope, 0.0)
        dex_no_action = round(
            float(np.clip(current_dex + proj_slope * 30, 0, 100)), 1)

        consequences = [
            f"Экстраполяция тренда (OLS): DEX снизится до {dex_no_action} за 30 дней"
            if proj_slope < 0 else
            "Тренд стагнирует: проблемные метрики останутся в жёлто-красной зоне",
        ]
        for _, m in problem.sort_values("advance").head(4).iterrows():
            consequences.append(
                f"«{m['metric']}» ({m['product']}) останется на {m['advance']}% от цели"
            )

        benefits = []
        for _, m in problem.sort_values("advance").head(4).iterrows():
            gain = 0.0
            if total_limit > 0:
                gain = round(
                    float(max(m["limit"] - m["value"], 0)) / total_limit * 100, 1)
            benefits.append(
                f"Доведение «{m['metric']}» ({m['product']}) до лимита даст +{gain} п к DEX"
            )
        if not benefits:
            benefits.append(
                "Все метрики в зелёной зоне — фокус на удержании текущего уровня качества")

        return {
            "noAction": {
                "title": "Без принятия мер",
                "description": (
                    f"Прогноз построен экстраполяцией текущего тренда (наклон {round(slope, 3)} п/день) на 30 дней. "
                    f"Проблемные метрики ({len(problem)}) продолжат создавать цифровое трение."
                ),
                "consequences": consequences,
                "impact": f"DEX через 30 дней: ≈ {dex_no_action} баллов"
            },
            "withAction": {
                "title": "С принятием мер",
                "description": (
                    "Расчёт: потенциальный прирост = Σ(лимит − значение) проблемных метрик / Σ лимитов × 100. "
                    f"Устранение отставаний даёт до +{round(potential_gain, 1)} п к DEX."
                ),
                "benefits": benefits,
                "impact": f"DEX при устранении отставаний: ≈ {dex_with_action} баллов"
            }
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
                "sub_scores": subs_map,
                "metrics": metrics_map,
            })
        return result

    # ------------------------------------------------------------------ #
    #  Полная сводка для дашборда
    # ------------------------------------------------------------------ #
    @classmethod
    def build_summary(cls, records: List[Metric], period: str) -> dict:
        if not records:
            return {
                "period": period,
                "dex_score": None,
                "quality": "grey",
                "history": [],
                "products": [],
                "insights": ["Нет данных за выбранный период."],
                "prediction": {"value": None, "confidence": 0, "trend": "flat", "description": "Нет данных."},
                "scenarios": None,
                "recommendations": [],
            }

        df = cls.prepare(records)
        if df.empty:
            return {
                "period": period,
                "dex_score": None,
                "quality": "grey",
                "history": [],
                "products": [],
                "insights": ["Для метрик за период не настроены лимиты."],
                "prediction": {"value": None, "confidence": 0, "trend": "flat", "description": "Нет данных."},
                "scenarios": None,
                "recommendations": [],
            }

        base_sums = MetricsCalculator.calculate_base_sums(df)
        dex_df = MetricsCalculator.get_dex_score(base_sums)
        dex_val = float(dex_df["Dex_score"].iloc[0])
        dex_quality = dex_df["quality"].iloc[0]

        history = cls.daily_series(df)
        prediction = cls.predict(history)
        insights = cls.insights(df, prediction)
        scenarios = cls.scenarios(df, prediction, dex_val)
        recommendations = cls.recommendations(df)
        products = cls.products_details(df)

        return {
            "period": period,
            "dex_score": dex_val,
            "quality": dex_quality,
            "history": history,
            "products": products,
            "insights": insights,
            "prediction": prediction,
            "scenarios": scenarios,
            "recommendations": recommendations,
        }
