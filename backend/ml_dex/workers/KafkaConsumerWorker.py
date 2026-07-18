import aiokafka
import asyncio
import logging
import time
from typing import Callable
from ml_dex.models.metrics_models import Metric, MetricBatch
from ml_dex.repositorys.MetricsRepository import MetricsRepository
from aiokafka.errors import KafkaConnectionError

logger = logging.getLogger(__name__)


class KafkaConsumerWorker():
    _consumer: aiokafka.AIOKafkaConsumer | None
    _stop_event: asyncio.Event
    _repo: MetricsRepository
    processed_count: int
    max_reconnect_delay: int
    _connected: bool

    def __init__(
        self,
        consumer_factory: Callable[[], aiokafka.AIOKafkaConsumer],
        repository: MetricsRepository,
    ):
        self._consumer_factory = consumer_factory
        self._consumer = None
        self._stop_event = asyncio.Event()
        self.repo = repository
        self.processed_count = 0
        self.max_reconnect_delay = 30.0
        self._connected = False
        self._last_error_log_time = 0.0
        self._error_log_interval = 10.0  # Логируем ошибки не чаще раза в 10 секунд

    async def start(self):
        reconnect_delay = 1.0
        first_connection = True

        while not self._stop_event.is_set():
            self._connected = False
            current_time = time.time()

            # Логируем попытку подключения только при первом старте или после долгого перерыва
            if first_connection or (current_time - self._last_error_log_time > 30):
                logger.info("🟡 Попытка подключения к Kafka...")
                first_connection = False

            try:
                self._consumer = self._consumer_factory()
                await self._consumer.start()
                self._connected = True
                logger.info("🟢 Успешное подключение к Kafka")
                reconnect_delay = 1.0
                self._last_error_log_time = 0.0

                while not self._stop_event.is_set():
                    try:
                        metrics_pack = await self._consumer.getmany(timeout_ms=2000, max_records=10000)
                    except KafkaConnectionError as e:
                        self._connected = False
                        current_time = time.time()
                        if current_time - self._last_error_log_time > self._error_log_interval:
                            logger.warning(
                                f"🔴 Потеряно соединение с Kafka | {e}")
                            self._last_error_log_time = current_time
                        break

                    if not metrics_pack:
                        continue

                    valid_metrics = []
                    for topic_partition, messages in metrics_pack.items():
                        for msg in messages:
                            try:
                                valid_metrics.append(Metric(**msg.value))
                            except Exception as e:
                                logger.error(
                                    f"🔴 Ошибка валидации | offset={msg.offset} | error={e}")

                    if valid_metrics:
                        try:
                            metrics_to_batch: MetricBatch = MetricBatch(
                                metrics=valid_metrics)
                            await self.repo.add_multiple(metrics_to_batch)
                            await self._consumer.commit()
                            self.processed_count += len(valid_metrics)
                            logger.info(
                                f"🟢 Успешная передача пакета из Kafka в БД ({len(valid_metrics)} записей)")

                        except Exception as e:
                            logger.critical(
                                f"🔴 Ошибка наполнения БД | error={e}", exc_info=True)

            except KafkaConnectionError as e:
                self._connected = False
                current_time = time.time()
                if current_time - self._last_error_log_time > self._error_log_interval:
                    logger.warning(
                        f"⚠️ Kafka connection failed | retry in {reconnect_delay:.1f}s | {e}")
                    self._last_error_log_time = current_time
                await asyncio.sleep(reconnect_delay)
                reconnect_delay = min(
                    reconnect_delay * 1.5, self.max_reconnect_delay)

            except asyncio.CancelledError:
                logger.info("🔴 Kafka consumer cancelled, stopping...")
                self._connected = False
                break

            except Exception as e:
                self._connected = False
                current_time = time.time()
                if current_time - self._last_error_log_time > self._error_log_interval:
                    logger.critical(
                        f"🔴 Kafka consumer error | retry in {reconnect_delay:.1f}s | {e}")
                    self._last_error_log_time = current_time
                await asyncio.sleep(reconnect_delay)
                reconnect_delay = min(
                    reconnect_delay * 1.5, self.max_reconnect_delay)

            finally:
                if self._consumer is not None:
                    try:
                        await self._consumer.stop()
                    except Exception as e:
                        logger.error(f"🔴 Error stopping consumer: {e}")
                    finally:
                        self._consumer = None
                        self._connected = False

    def stop(self):
        logger.info("🔴 Kafka consumer завершает работу")
        self._stop_event.set()
        self._connected = False
