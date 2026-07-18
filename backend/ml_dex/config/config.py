import operator
import yaml
import logging

from ml_dex.config.settings import get_settings

logger = logging.getLogger(__name__)

# 1. Загрузка YAML из Settings (который уже прочитал .env.local)
settings = get_settings()
yaml_content = settings.METRIC_CONFIG_YAML

if not yaml_content:
    raise ValueError(
        "Переменная METRIC_CONFIG_YAML не задана. "
        "Поместите содержимое config.yaml в .env.local или переменные окружения."
    )

_raw = yaml.safe_load(yaml_content)
logger.info(
    "Конфигурация метрик загружена из переменной окружения METRIC_CONFIG_YAML")
# 2. Прямой маппинг
METRIC_HIERARCHY = _raw["metric_hierarchy"]
METRIC_LIMIT = _raw["metric_limit"]
SUB_SCORE_WEIGHTS_ABSOLUTE = _raw["sub_score_weights_absolute"]
GROUP_TO_SUBSCORE_MAP = _raw["group_to_subscore_map"]
SCORE_COLOR_DEFAULT = _raw["score_color_default"]

# 3. Преобразование списков в set
METRICS_CONFIG = {k: set(v) for k, v in _raw["metrics_config"].items()}

# 4. Восстановление лямбд из декларативного формата
_OPS_MAP = {
    "lt": operator.lt, "lte": operator.le,
    "gt": operator.gt, "gte": operator.ge, "eq": operator.eq
}


def _reconstruct_rules(raw_rules: list[dict]) -> list[tuple[callable, str]]:
    rules = []
    for rule in raw_rules:
        op_func = _OPS_MAP[rule["operator"]]
        thr = rule["threshold"]
        color = rule["color"]
        # Восстанавливаем lambda x: x < thr. Default-аргументы ловят значения из цикла.
        def func(x, _op=op_func, _thr=thr): return _op(x, _thr)
        rules.append((func, color))
    return rules


SCORE_COLOR_RULES = _reconstruct_rules(_raw["score_color_rules"])

# 5. Автогенерация
metric_to_group = {
    metric: group
    for group, metrics in METRICS_CONFIG.items()
    for metric in metrics
}

group_to_sub_score = {
    group: sub_score
    for sub_score, groups in METRIC_HIERARCHY.items()
    # итерирует по ключам вложенного dict ("ES", "AS", "CS")
    for group in groups
}
