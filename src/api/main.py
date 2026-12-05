"""FastAPI app. Run: uvicorn src.api.main:app --reload  ->  http://localhost:8000/docs"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import agents, datasets, models, runs
from src.config import get_settings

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
