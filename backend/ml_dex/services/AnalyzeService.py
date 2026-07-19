import asyncio
import json
import logging
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from ml_dex.models.AnalyzeService_models import FetchAnalyzeQuery
from ml_dex.repositorys.MetricsRepository import MetricsRepository
from ml_dex.services.CalculatorServices import MetricsCalculator
from ml_dex.models.MetricsRepository_models import FetchMetricsQuery

logger = logging.getLogger(__name__)


class AnalysisService:

    @staticmethod
    def _safe_df_to_dict(df: pd.DataFrame) -> list[dict[str, Any]]:
        """Безопасно конвертирует DataFrame в список словарей, заменяя NaN/inf на None."""
        return (
            df.replace([np.inf, -np.inf], np.nan)
            .astype(object)
            .where(df.notna(), None)
            .to_dict(orient="records")
        )

    @staticmethod
    def _format_metrics_for_prompt(data: dict) -> str:
        """Конвертирует результат анализа в JSON-строку для промпта"""
        return json.dumps(data, ensure_ascii=False, indent=2, default=str)

    @staticmethod
    async def run_analysis(
        repo: MetricsRepository,
        query: FetchAnalyzeQuery
    ) -> dict:
        logger.info(
            f'Начат сбор данных по продукту {query.products} за период {query.start_date} - {query.end_date}')

        db_query = FetchMetricsQuery(
            start_date=query.start_date,
            end_date=query.end_date,
            products=query.products,
            metrics=[]
        )

        dataset = await repo.fetch_metrics(db_query)

        # Проверка на пустой результат
        if not dataset.metrics:
            logger.warning(
                f"Не найдено метрик для продукта (-ов) {query.products} за период {query.start_date} - {query.end_date}")
            return {
                "period": f'{query.start_date} - {query.end_date}',
                "products": query.products,
                "metrics": {
                    "product_scores": [],
                    "sub_scores": [],
                    "group_scores": [],
                    "enriched_mean_data": []
                }
            }

        enriched_dataset = await asyncio.to_thread(MetricsCalculator.enrich, dataset.metrics)

        enriched_mean_dataset, base_sum = await asyncio.gather(
            asyncio.to_thread(
                MetricsCalculator.calculate_mean_metrics_value, enriched_dataset),
            asyncio.to_thread(
                MetricsCalculator.calculate_base_sums, enriched_dataset)
        )

        results = await asyncio.gather(
            asyncio.to_thread(MetricsCalculator.get_group_scores, base_sum),
            asyncio.to_thread(MetricsCalculator.get_sub_scores, base_sum),
            asyncio.to_thread(MetricsCalculator.get_product_scores, base_sum),
            asyncio.to_thread(MetricsCalculator.get_dex_score, base_sum),
            asyncio.to_thread(
                MetricsCalculator.split_best_worst, enriched_mean_dataset)
        )

        group_score_df = results[0]
        sub_score_df = results[1]
        product_score_df = results[2]
        dex_score_df = results[3]
        best_metrics, worst_metrics = results[4]

        if len(product_score_df) == 1:
            portfolio_traffic_light = []
        else:
            portfolio_traffic_light = MetricsCalculator.calculate_portfolio_traffic_light(
                product_score_df, sub_score_df
            )

        combine_result = {
            "period": f'{query.start_date} - {query.end_date}',
            "products": query.products,
            "is_single_product": len(query.products) == 1,
            "metrics": {
                "DEX_score": AnalysisService._safe_df_to_dict(dex_score_df),
                "product_scores": AnalysisService._safe_df_to_dict(product_score_df),
                "sub_scores": AnalysisService._safe_df_to_dict(sub_score_df),
                "group_scores": AnalysisService._safe_df_to_dict(group_score_df),
                "enriched_mean_data": AnalysisService._safe_df_to_dict(enriched_mean_dataset),
                "best_metrics": AnalysisService._safe_df_to_dict(best_metrics),
                "worst_metrics": AnalysisService._safe_df_to_dict(worst_metrics),
                "portfolio_traffic_light": portfolio_traffic_light,
            }
        }

        logger.info(
            f'Сбор и анализ данных по продукту {query.products} успешно завершён')
        return combine_result

    @staticmethod
    async def run_giga_analysis(
        combine_result: dict,
        llm: Any,
        parse_json: bool = False,
    ) -> Optional[Union[dict, str]]:
        """
        Запускает анализ через GigaChat.

        Args:
            combine_result: Данные для анализа
            llm: Экземпляр GigaChat
            parse_json: Если True - возвращает dict, если False - возвращает str
        """
        logger.info(f'Начат анализ через GigaChat (structured={parse_json})')

        try:
            from ml_dex.services.AgentResponse import AgentResponse
            giga_agent = AgentResponse(llm)
            metrics_info = AnalysisService._format_metrics_for_prompt(
                combine_result)

            analyse_result = await giga_agent.get_response_from_ai(
                metrics_info,
                parse_json=parse_json
            )

            if not analyse_result:
                logger.warning("GigaChat вернул пустой ответ")
                return None

            logger.info('Анализ через GigaChat успешно завершён')
            return analyse_result

        except Exception as e:
            logger.error(
                f"Ошибка во время анализа GigaChat: {e}", exc_info=True)
            return None
