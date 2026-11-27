from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi import FastAPI
from fastapi import Request
from fastapi.responses import JSONResponse

from app.routers.auth import router as auth_router
from app.routers.banking import router as banking_router
from app.routers.health import router as health_router
from app.routers.rag import router as rag_router

app = FastAPI(title="BankMind AI", version="1.0.0")
app.include_router(health_router)
app.include_router(auth_router)
app.include_router(banking_router)
app.include_router(rag_router)


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    if request.url.path.startswith("/auth/"):
        safe_errors = [
            {
                "loc": error.get("loc"),
                "msg": error.get("msg"),
                "type": error.get("type"),
            }
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"detail": jsonable_encoder(safe_errors)},
        )

    return await request_validation_exception_handler(request, exc)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "application": "BankMind AI",
        "version": "1.0.0",
        "status": "running",
    }
