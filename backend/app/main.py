from contextlib import asynccontextmanager
import importlib

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api import health, models_api, tensor_api, trace_api
from .api.runtime import Runtime
from .config import MAX_CACHED_TRACES, VERSION

OPTIONAL_ROUTERS = ("params_api", "surgery_api", "training_api", "interp_api")


def create_app(cache_capacity: int = MAX_CACHED_TRACES) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            # 释放模型和追踪张量；再次启动时使用独立的运行时。
            app.state.runtime = Runtime(cache_capacity)

    app = FastAPI(title="GlassBox AI 数值显微镜", version=VERSION, lifespan=lifespan)
    app.state.runtime = Runtime(cache_capacity)
    app.add_middleware(
        CORSMiddleware, allow_origin_regex=r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?",
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"], allow_headers=["*"],
        expose_headers=list(tensor_api.SLICE_HEADERS),
    )
    for module in (health, models_api, trace_api, tensor_api):
        app.include_router(module.router, prefix="/api")
    for name in OPTIONAL_ROUTERS:
        try:
            mod = importlib.import_module(f".api.{name}", package=__package__)
        except ModuleNotFoundError as exc:
            if exc.name in {f"{__package__}.api.{name}", f"app.api.{name}"}:
                continue
            raise
        if hasattr(mod, "router"):
            app.include_router(mod.router, prefix="/api")

    @app.exception_handler(KeyError)
    async def missing(request: Request, exc: KeyError):
        return JSONResponse({"detail": "找不到指定的模型、追踪、算子或张量"}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid_argument(request: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        fields = [".".join(map(str, err["loc"])) for err in exc.errors()]
        return JSONResponse({"detail": "请求字段无效", "fields": fields}, status_code=422)

    return app


app = create_app()
