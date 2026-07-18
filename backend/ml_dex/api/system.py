import time
from fastapi import APIRouter, HTTPException, status, Depends, Request
from ml_dex.dependens.dependens import verify_basic_auth

router = APIRouter(
    prefix="/system",
    tags=["System"],
    dependencies=[Depends(verify_basic_auth)]
)


@router.get(
    "/health",
    summary="Проверка работоспособности (Health Check)",
    description="Проверяет доступность БД (SQLite) и LLM."
)
async def health_check(request: Request):
    """
    Возвращает 200 OK, если критические компоненты работают, или 503 Service Unavailable.
    """
    components = {}
    overall_status = "healthy"
    http_status = status.HTTP_200_OK

    # 1. Проверка Базы Данных (Критично)
    try:
        repo = request.app.state.repo
        start_time = time.perf_counter()
        await repo.health_check()
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        components["database"] = {
            "status": "up",
            "engine": "sqlite3",
            "latency_ms": latency_ms
        }
    except Exception as e:
        components["database"] = {"status": "down", "error": str(e)}
        overall_status = "unhealthy"
        http_status = status.HTTP_503_SERVICE_UNAVAILABLE

    # 2. Проверка LLM (не критично)
    llm = getattr(request.app.state, "llm", None)
    components["llm"] = {"status": "up" if llm is not None else "down"}
    if llm is None and overall_status == "healthy":
        overall_status = "degraded"

    response = {
        "status": overall_status,
        "version": request.app.version if hasattr(request.app, "version") else "unknown",
        "components": components
    }

    if http_status != status.HTTP_200_OK:
        raise HTTPException(
            status_code=http_status,
            detail=response
        )

    return response
