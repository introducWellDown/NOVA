from fastapi import APIRouter
from ml_dex.api.metrics import router as metrics_router
from ml_dex.api.analyze import router as analyze_router
from ml_dex.api.system import router as system_router
from ml_dex.api.dashboard import router as dashboard_router

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(metrics_router)
api_router.include_router(analyze_router)
api_router.include_router(system_router)
api_router.include_router(dashboard_router)
