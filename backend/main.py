import os
import sys

# Ensure backend and bundled summary.ai directories are on sys.path so local modules
# (routes, auth, models, summary.ai, think) resolve correctly from any working directory.
_backend_dir = os.path.dirname(os.path.abspath(__file__))
_summary_ai_dir = os.path.join(_backend_dir, "summary.ai")
for _p in [_backend_dir, _summary_ai_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from routes import auth_routes, ai_routes
from starlette.middleware.base import BaseHTTPMiddleware

load_dotenv()

# Mirror LANGSMITH_* env vars to LANGCHAIN_* so both langsmith and LangChain auto-trace.
if os.getenv("LANGSMITH_API_KEY") and not os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGSMITH_API_KEY").strip('"\'')
if os.getenv("LANGSMITH_PROJECT") and not os.getenv("LANGCHAIN_PROJECT"):
    os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT").strip('"\'')
if os.getenv("LANGSMITH_TRACING", "").lower() == "true":
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
if os.getenv("LANGCHAIN_PROJECT"):
    os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT").strip('"\'')

app = FastAPI(title="HackIndia API")

FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")

origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]
if FRONTEND_URL and FRONTEND_URL not in origins:
    origins.append(FRONTEND_URL)
for _vercel_host in (os.getenv("VERCEL_URL"), os.getenv("VERCEL_PROJECT_PRODUCTION_URL")):
    if _vercel_host:
        _vercel_origin = f"https://{_vercel_host}"
        if _vercel_origin not in origins:
            origins.append(_vercel_origin)


def _is_allowed_origin(origin: str) -> bool:
    if not origin:
        return False
    if origin in origins:
        return True
    if origin.startswith("http://localhost:") or origin.startswith("http://127.0.0.1:"):
        return True
    return False


# ─── Force CORS headers on allowed origins (including 500/502 errors) ─────────
# This middleware runs BEFORE any route handler so even crash responses get headers
class ForceCORSMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        origin = request.headers.get("origin")
        allowed = _is_allowed_origin(origin) if origin else False

        # Handle preflight OPTIONS immediately
        if request.method == "OPTIONS":
            response = JSONResponse(content={}, status_code=200)
            if allowed:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type, Accept, Cookie"
            response.headers["Access-Control-Max-Age"] = "86400"
            return response

        try:
            response = await call_next(request)
        except Exception:
            response = JSONResponse(
                content={"detail": "Internal server error"},
                status_code=500
            )

        if allowed:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type, Accept, Cookie"
        return response

# Standard CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Outermost layer (added last in Starlette) to force CORS on preflights and crashes
app.add_middleware(ForceCORSMiddleware)

app.include_router(auth_routes.router, prefix="/auth", tags=["auth"])
app.include_router(ai_routes.router, prefix="/api", tags=["api"])

@app.get("/")
def health_check():
    return {"status": "HackIndia API running"}

@app.get("/ping")
def ping():
    """Lightweight keep-alive endpoint — called by frontend to prevent cold starts"""
    return {"pong": True}

@app.on_event("startup")
def startup_event():
    # Attempt to pre-load the embedding model during startup (best-effort, non-blocking)
    try:
        from embedding.embedder import _get_text_model
        print("Pre-loading embedding model...")
        _get_text_model()
        print("Model pre-loaded successfully!")
    except Exception as e:
        print(f"Note: ML model not pre-loaded (will use fallback): {e}")

