from routes.auth import router as auth_router
from routes.config import router as config_router
from routes.health import router as health_router
from routes.stream import router as stream_router

__all__ = ["auth_router", "config_router", "health_router", "stream_router"]
