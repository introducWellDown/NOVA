import pandas as pd
import numpy as np
import logging
import pprint
from typing import List, Tuple, Callable, Any
from ml_dex.models.metrics_models import Metric
from ml_dex.config.config import (metric_to_group,
                                  GROUP_TO_SUBSCORE_MAP,
                                  METRIC_LIMIT,
                                  SUB_SCORE_WEIGHTS_ABSOLUTE,
                                  SCORE_COLOR_RULES,
                                  SCORE_COLOR_DEFAULT)

logger = logging.getLogger(__name__)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_colwidth", None)


def _log_dataframe(name: str, df: pd.DataFrame):
    if df is not None and not df.empty:
        logger.info(f"\n{'='*20} {name} {'='*20}\n{df.to_string()}\n")
    else:
        logger.info(
            f"\n{'='*20} {name} {'='*20}\n[Пустой DataFrame или None]\n")


def _log_dict(name: str, data: dict):
    logger.info(
        f"\n{'='*20} {name} {'='*20}\n{pprint.pformat(data, width=100)}\n")


class MetricsCalculator:

    @staticmethod
    def _apply_rules_to_series(
        series: pd.Series,
        rules: List[Tuple[Callable, Any]],
        default: Any
    ) -> pd.Series:
        conditions = [rule(series) for rule, _ in rules]
        choices = [label for _, label in rules]
        return np.select(conditions, choices, default=default)

    def _join_unique(x): return ", ".join(sorted(set(map(str, x))))

    @staticmethod
    def enrich(records: List[Metric]) -> pd.DataFrame:
        records_df: pd.DataFrame = pd.DataFrame(
            [r.model_dump() for r in records])
        records_df["group_of_metric"] = records_df["metric"].map(
            metric_to_group)

        def _get_sub_score(record):
            group = record["group_of_metric"]
            product = record["product"]
            return (
                GROUP_TO_SUBSCORE_MAP.get(group, {}).get(product)
                or GROUP_TO_SUBSCORE_MAP.get(group, {}).get("DEFAULT", "UNKNOWN")
            )

        records_df["sub_score"] = records_df.apply(_get_sub_score, axis=1)

        limits: pd.DataFrame = pd.DataFrame(METRIC_LIMIT).stack()
        limits.index.names = ["product", "metric"]
        limits.name = "limit"

        records_df = records_df.merge(
            limits, left_on=["product", "metric"], right_index=True, how="left"
        )

        records_df["advance"] = np.where(
            (records_df["limit"] == 0) & (records_df["value"] >= 0),
            100.0,
            records_df["value"] / records_df["limit"] * 100
        )

        records_df["quality"] = MetricsCalculator._apply_rules_to_series(
            records_df["advance"], SCORE_COLOR_RULES, SCORE_COLOR_DEFAULT)

        records_df["advance"] = records_df["advance"].round(2)

        records_df = records_df.sort_values(
            by=["advance"], ascending=False).reset_index(drop=True)

        _log_dataframe("enrich (records_df)", records_df)
        return records_df

    @staticmethod
    def calculate_portfolio_traffic_light(
        product_scores_df: pd.DataFrame,
        sub_scores_df: pd.DataFrame
    ) -> dict:
        """
        Рассчитывает "Светофор портфеля".
        Логика для best/worst:
        - Если в категории ОДИН продукт и он НЕ в red → он best, worst = "—"
        - Если в категории ОДИН продукт и он в red → он worst, best = "—"
        - Если продуктов несколько → стандартный min/max
        """

        def _get_stats(df: pd.DataFrame, score_col: str) -> dict:
            if df.empty:
                return {"green": 0, "yellow": 0, "red": 0, "worst": "—", "best": "—"}

            # Считаем количество статусов
            counts = df["quality"].value_counts().to_dict()
            green = int(counts.get("green", 0))
            yellow = int(counts.get("yellow", 0))
            red = int(counts.get("red", 0))

            # ВАЖНО: определяем "единственность" по числу уникальных продуктов
            # ИМЕННО В ЭТОМ (возможно отфильтрованном) датафрейме
            unique_products = df["product"].nunique()
            is_single = (unique_products == 1)

            if is_single:
                quality = df["quality"].iloc[0]
                product_name = df["product"].iloc[0]
                score = df[score_col].iloc[0]

                if pd.isna(score):
                    score_str = "—"
                else:
                    score_str = str(score)

                if quality == "red":
                    return {
                        "green": green, "yellow": yellow, "red": red,
                        "worst": f"{product_name} ({score_str})",
                        "best": "—"
                    }
                else:
                    return {
                        "green": green, "yellow": yellow, "red": red,
                        "worst": "—",
                        "best": f"{product_name} ({score_str})" if score_str != "—" else "—"
                    }

            # Для нескольких продуктов — стандартная логика min/max
            valid_df = df.dropna(subset=[score_col])
            if valid_df.empty:
                return {"green": green, "yellow": yellow, "red": red, "worst": "—", "best": "—"}

            worst_idx = valid_df[score_col].idxmin()
            best_idx = valid_df[score_col].idxmax()

            worst_product = valid_df.loc[worst_idx, "product"]
            worst_value = valid_df.loc[worst_idx, score_col]
            best_product = valid_df.loc[best_idx, "product"]
            best_value = valid_df.loc[best_idx, score_col]

            worst_str = f"{worst_product} ({worst_value})"
            best_str = f"{best_product} ({best_value})" if worst_product != best_product else "—"

            return {"green": green, "yellow": yellow, "red": red, "worst": worst_str, "best": best_str}

        # Убираем глобальный is_single_product — теперь он определяется внутри _get_stats
        tech_stats = _get_stats(product_scores_df, "Tech_score")
        as_stats = _get_stats(
            sub_scores_df[sub_scores_df["sub_score"] == "AS"], "Sub_Score")
        cs_stats = _get_stats(
            sub_scores_df[sub_scores_df["sub_score"] == "CS"], "Sub_Score")
        es_stats = _get_stats(
            sub_scores_df[sub_scores_df["sub_score"] == "ES"], "Sub_Score")

        result = {
            "technical": tech_stats,
            "application": as_stats,
            "collaboration": cs_stats,
            "endpoint": es_stats
        }

        _log_dict("calculate_portfolio_traffic_light", result)
        return result

    @staticmethod
    def calculate_base_sums(enriched_data: pd.DataFrame) -> pd.DataFrame:
        df = (
            enriched_data
            .groupby(["product", "sub_score", "group_of_metric"])
            .agg(Sum_value=("value", "sum"), Sum_limit=("limit", "sum"))
            .reset_index()
        )

        df["advance"] = np.where(
            (df["Sum_limit"] == 0) & (df["Sum_value"] >= 0),
            100.0,
            df["Sum_value"] / df["Sum_limit"] * 100
        )

        df["quality"] = MetricsCalculator._apply_rules_to_series(
            df["advance"], SCORE_COLOR_RULES, SCORE_COLOR_DEFAULT)

        df["advance"] = df["advance"].round(2)

        _log_dataframe("calculate_base_sums", df)
        return df

    @staticmethod
    def calculate_mean_metrics_value(enriched_data: pd.DataFrame) -> pd.DataFrame:
        grouped_data = enriched_data.groupby(["product", "metric"], as_index=False).agg(
            value=("value", "mean"),
            group_of_metric=("group_of_metric",
                             MetricsCalculator._join_unique),
            sub_score=("sub_score", MetricsCalculator._join_unique),
            limit=("limit", "mean"),
        )

        grouped_data["advance"] = np.where(
            (grouped_data["limit"] == 0) & (grouped_data["value"] >= 0),
            100.0,
            grouped_data["value"] / grouped_data["limit"] * 100
        )

        grouped_data["quality"] = MetricsCalculator._apply_rules_to_series(
            grouped_data["advance"], SCORE_COLOR_RULES, SCORE_COLOR_DEFAULT)

        grouped_data["value"] = grouped_data["value"].round(2)
        grouped_data["limit"] = grouped_data["limit"].round(2)
        grouped_data["advance"] = grouped_data["advance"].round(2)

        grouped_data = grouped_data.sort_values(
            by=["advance"], ascending=False).reset_index(drop=True)

        _log_dataframe("calculate_mean_metrics_value", grouped_data)
        return grouped_data

    @staticmethod
    def split_best_worst(df, n=5):
        if df.empty:
            return df.copy(), df.copy()

        take_n = min(n, len(df) // 2)
        df_best = df.head(take_n)
        df_worst = df.tail(take_n).sort_values(by=["advance"], ascending=True)

        _log_dataframe(f"split_best_worst (Best {take_n})", df_best)
        _log_dataframe(f"split_best_worst (Worst {take_n})", df_worst)

        return df_best.reset_index(drop=True), df_worst.reset_index(drop=True)

    @staticmethod
    def get_group_scores(base_sums: pd.DataFrame) -> pd.DataFrame:
        df = base_sums.copy()

        df["Group_Score"] = np.where(
            (df["Sum_limit"] == 0) & (df["Sum_value"] >= 0),
            100.0,
            df["Sum_value"] / df["Sum_limit"] * 100
        )

        df["quality"] = MetricsCalculator._apply_rules_to_series(
            df["Group_Score"], SCORE_COLOR_RULES, SCORE_COLOR_DEFAULT)

        df["Group_Score"] = df["Group_Score"].round(2)

        df = df[["product", "sub_score", "group_of_metric", "Group_Score", "quality"]] \
            .sort_values(by=['Group_Score'], ascending=False)

        _log_dataframe("get_group_scores", df)
        return df

    @staticmethod
    def get_sub_scores(base_sums: pd.DataFrame) -> pd.DataFrame:
        df = (
            base_sums
            .groupby(["product", "sub_score"])
            .agg(Sum_value=("Sum_value", "sum"), Sum_limit=("Sum_limit", "sum"))
            .reset_index()
        )

        df["Sub_Score"] = np.where(
            (df["Sum_limit"] == 0) & (df["Sum_value"] >= 0),
            100.0,
            df["Sum_value"] / df["Sum_limit"] * 100
        )

        df["quality"] = MetricsCalculator._apply_rules_to_series(
            df["Sub_Score"], SCORE_COLOR_RULES, SCORE_COLOR_DEFAULT)

        df["Sub_Score"] = df["Sub_Score"].round(2)

        result = df[["product", "sub_score", "Sub_Score", "quality"]]
        _log_dataframe("get_sub_scores", result)
        return result

    @staticmethod
    def get_product_scores(base_sums: pd.DataFrame) -> pd.DataFrame:
        df = base_sums.copy()
        df["Raw_Weight"] = df["sub_score"].map(
            SUB_SCORE_WEIGHTS_ABSOLUTE).fillna(0)

        def safe_div(x):
            s = x.sum()
            return x / s if s != 0 else 0.0

        df["Weight"] = df.groupby("product")["Raw_Weight"].transform(safe_div)
        df["Weighted_value"] = df["Sum_value"] * df["Weight"]
        df["Weighted_limit"] = df["Sum_limit"] * df["Weight"]

        prod_agg = (
            df.groupby("product")
            .agg(
                Total_Weighted_value=("Weighted_value", "sum"),
                Total_Weighted_limit=("Weighted_limit", "sum"),
            )
            .reset_index()
        )

        prod_agg["Tech_score"] = np.where(
            (prod_agg["Total_Weighted_limit"] == 0) & (
                prod_agg["Total_Weighted_value"] >= 0),
            100.0,
            prod_agg["Total_Weighted_value"] /
            prod_agg["Total_Weighted_limit"] * 100
        )

        prod_agg["quality"] = MetricsCalculator._apply_rules_to_series(
            prod_agg["Tech_score"], SCORE_COLOR_RULES, SCORE_COLOR_DEFAULT)

        prod_agg["Tech_score"] = prod_agg["Tech_score"].round(2)

        result = prod_agg[["product", "Tech_score", "quality"]]
        _log_dataframe("get_product_scores", result)
        return result

    @staticmethod
    def get_dex_score(base_sums: pd.DataFrame) -> pd.DataFrame:
        """
        Расчёт DEX с максимальной точностью.
        Округление до 2 знаков применяется ТОЛЬКО к финальному результату.
        """
        df = base_sums.copy()
        num_products = df["product"].nunique()

        if num_products <= 1:
            total_value = df["Sum_value"].sum()
            total_limit = df["Sum_limit"].sum()

            if (total_limit == 0) and (total_value >= 0):
                dex_score_val = 100.0
            elif total_limit == 0:
                dex_score_val = 0.0
            else:
                dex_score_val = (total_value / total_limit) * 100
        else:
            sub_agg = df.groupby("sub_score").agg(
                Sum_val=("Sum_value", "sum"),
                Sum_lim=("Sum_limit", "sum")
            ).reset_index()

            valid_sub = sub_agg[sub_agg["Sum_lim"] > 0].copy()

            if valid_sub.empty:
                dex_score_val = 0.0
            else:
                valid_sub["score"] = valid_sub["Sum_val"] / \
                    valid_sub["Sum_lim"] * 100
                dex_score_val = valid_sub["score"].mean()

        dex_score_val = round(dex_score_val, 2)

        products_str = ", ".join(df["product"].dropna().unique().astype(str))

        result_df = pd.DataFrame({
            "product": [products_str],
            "Dex_score": [dex_score_val]
        })

        result_df["quality"] = MetricsCalculator._apply_rules_to_series(
            result_df["Dex_score"],
            SCORE_COLOR_RULES,
            SCORE_COLOR_DEFAULT
        )

        _log_dataframe("get_dex_score", result_df)
        return result_df
