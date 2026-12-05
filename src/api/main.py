"""FastAPI app. Run: uvicorn src.api.main:app --reload  ->  http://localhost:8000/docs"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import agents, datasets, models, runs
from src.config import ROOT, get_settings

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="AutoML Routing Backend",
    version="0.1.0",
    description="CRISP-DM multi-agent AutoML workflow: upload data, describe the use case, approve gates, "
                "get a tuned model and plain-language predictions.",
)
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

for r in (datasets.router, runs.router, models.router, agents.router):
    app.include_router(r)


@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/ui/")


# lean web frontend (frontend/), same origin as the API -> no CORS needed
if (ROOT / "frontend").is_dir():
    app.mount("/ui", StaticFiles(directory=ROOT / "frontend", html=True), name="ui")
