from routes.auth import router as auth_router
from routes.coach import router as coach_router
from routes.config import router as config_router
from routes.health import router as health_router
from routes.join import router as join_router
from routes.profiles import router as profiles_router
from routes.prompt_sets import router as prompt_sets_router
from routes.sessions import router as sessions_router
from routes.stream import router as stream_router
from routes.users import router as users_router

__all__ = [
    "auth_router",
    "coach_router",
    "config_router",
    "health_router",
    "join_router",
    "profiles_router",
    "prompt_sets_router",
    "sessions_router",
    "stream_router",
    "users_router",
]
