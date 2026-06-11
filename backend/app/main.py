from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.chat import models as chat_models  # noqa: F401
from app.auth.routes import router as auth_router
from app.chat.routes import router as chat_router
from app.core.config import settings
from app.documents import models as document_models  # noqa: F401
from app.documents.routes import router as documents_router
from app.evaluation import models as evaluation_models  # noqa: F401
from app.rag.routes import router as rag_router
from app.users import models as user_models  # noqa: F401


api = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.PROJECT_VERSION,
    description="Backend API pour un assistant medical RAG en francais.",
)

api.include_router(auth_router, prefix=settings.API_PREFIX)
api.include_router(documents_router, prefix=settings.API_PREFIX)
api.include_router(chat_router, prefix=settings.API_PREFIX)
api.include_router(rag_router, prefix=settings.API_PREFIX)


@api.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "backend",
        "project": settings.PROJECT_NAME,
        "version": settings.PROJECT_VERSION,
    }


app = CORSMiddleware(
    api,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
