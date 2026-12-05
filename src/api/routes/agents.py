from fastapi import APIRouter
from pydantic import BaseModel

from src.llm.registry import describe_agents

router = APIRouter(prefix="/agents", tags=["agents"])


class AgentInfo(BaseModel):
    agent: str
    base_url: str | None
    model: str | None
    api_key_env: str | None
    mode: str  # "llm" | "fallback"


@router.get("", response_model=list[AgentInfo], summary="LLM provider per agent (no secrets)")
def list_agents():
    return describe_agents()
