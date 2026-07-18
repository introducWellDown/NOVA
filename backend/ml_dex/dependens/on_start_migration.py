import asyncio
import logging
import multiprocessing
import sys
import shutil

from pathlib import Path

from alembic.config import Config
from alembic import command
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
    RetryError,
)

logger = logging.getLogger(__name__)

MIGRATION_TIMEOUT = 30


# ─────────────── Синхронная часть (внутри процесса) ───────────────

def _find_project_root() -> Path:
    current = Path(__file__).resolve().parent
    for parent in [current] + list(current.parents):
        if (parent / 'alembic.ini').exists():
            return parent
        if parent == parent.parent:
            break
    return Path(__file__).resolve().parents[2]


def _run_migrations_in_process(base_path: str, result_queue: multiprocessing.Queue):
    try:
        alembic_cfg_path = Path(base_path) / 'alembic.ini'
        alembic_scripts_path = Path(base_path) / 'migrations'

        if not alembic_cfg_path.exists():
            result_queue.put(
                ("error", f"Конфиг не найден: {alembic_cfg_path}"))
            return
        if not alembic_scripts_path.exists():
            result_queue.put(
                ("error", f"Папка alembic не найдена: {alembic_scripts_path}"))
            return

        alembic_cfg = Config(str(alembic_cfg_path))
        alembic_cfg.set_main_option(
            'script_location', str(alembic_scripts_path))
        command.upgrade(alembic_cfg, 'head')
        result_queue.put(("success", "Миграции выполнены успешно"))

    except Exception as e:
        result_queue.put(("error", f"{type(e).__name__}: {e}"))


# ─────────────── Асинхронная часть с ретраями ───────────────

@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type(
        (ConnectionError, TimeoutError, OSError, RuntimeError)),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
async def run_migrations_on_startup() -> bool:
    """Запуск миграций в отдельном процессе с ретраями."""
    logger.info("🔧 Инициализация миграций базы данных...")

    if getattr(sys, 'frozen', False):
        # В режиме .exe sys._MEIPASS доступен ТОЛЬКО ДЛЯ ЧТЕНИЯ.
        # Копируем миграции в папку рядом с .exe, где разрешена запись.
        exe_dir = Path(sys.executable).parent
        target_alembic = exe_dir / 'alembic.ini'
        target_migrations = exe_dir / 'migrations'
        source_alembic = Path(sys._MEIPASS) / 'alembic.ini'
        source_migrations = Path(sys._MEIPASS) / 'migrations'

        if not target_alembic.exists() and source_alembic.exists():
            shutil.copy(source_alembic, target_alembic)
        if not target_migrations.exists() and source_migrations.exists():
            shutil.copytree(source_migrations, target_migrations)

        base_path = str(exe_dir)
    else:
        base_path = str(_find_project_root())

    result_queue = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=_run_migrations_in_process,
        args=(base_path, result_queue),
        daemon=True,
    )
    process.start()
    logger.info("Миграции запущены (PID: %d)...", process.pid)

    try:
        # Ждём завершения или таймаут
        for _ in range(MIGRATION_TIMEOUT * 10):
            if not process.is_alive():
                break
            await asyncio.sleep(0.1)
        else:
            logger.error("🔴 Таймаут миграций (%d сек). Убиваю PID: %d",
                         MIGRATION_TIMEOUT, process.pid)
            process.terminate()
            process.join(timeout=3)
            if process.is_alive():
                process.kill()
                process.join()
            # Бросаем TimeoutError — tenacity сделает ретрай
            raise TimeoutError(f"Миграции зависли ({MIGRATION_TIMEOUT} сек)")

        if result_queue.empty():
            raise RuntimeError("Процесс миграций завершился без результата")

        status, message = result_queue.get()
        if status == "success":
            logger.info("🟢 %s", message)
            return True

        # БД недоступна → ретрай; синтаксическая ошибка → падение
        if any(kw in message for kw in ("Connection", "Timeout", "refused", "1225")):
            raise ConnectionError(f"Ошибка подключения к БД: {message}")
        raise RuntimeError(f"Ошибка миграций: {message}")

    finally:
        if process.is_alive():
            process.terminate()
