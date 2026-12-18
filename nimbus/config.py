from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

ROOT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AuthIdentity:
    user_id: str
    tenant_id: str
    role: str


@dataclass(frozen=True)
class Settings:
    database_url: str
    domain_api_url: str
    agent_api_url: str
    llm_provider: str
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    embedding_provider: str
    embedding_model: str
    embedding_base_url: str
    embedding_api_key: str
    config_preset: str
    token_alice: str
    token_anton: str
    token_olga: str
    token_boris: str
    internal_admin_token: str
    hydra_cfg: DictConfig

    @property
    def token_map(self) -> dict[str, AuthIdentity]:
        return {
            self.token_alice: AuthIdentity("alice", "aurora", "user"),
            self.token_anton: AuthIdentity("anton", "aurora", "user"),
            self.token_olga: AuthIdentity("olga", "aurora", "operator"),
            self.token_boris: AuthIdentity("boris", "borealis", "user"),
        }

    @property
    def user_tokens(self) -> dict[str, str]:
        return {
            "alice": self.token_alice,
            "anton": self.token_anton,
            "olga": self.token_olga,
            "boris": self.token_boris,
        }

    @property
    def all_secrets(self) -> list[str]:
        vals = [
            self.llm_api_key,
            self.embedding_api_key,
            self.token_alice,
            self.token_anton,
            self.token_olga,
            self.token_boris,
            self.internal_admin_token,
        ]
        return [v for v in vals if v]


def load_hydra_config(preset: str | None = None) -> DictConfig:
    """Compose Hydra config for the requested preset."""
    preset_name = preset or os.getenv("CONFIG_PRESET", "baseline")
    conf_dir = str((ROOT_DIR / "conf").resolve())
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=conf_dir):
        return compose(config_name="config", overrides=[f"preset={preset_name}"])


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings from environment and Hydra configuration."""
    load_dotenv(ROOT_DIR / ".env", override=False)
    preset = os.getenv("CONFIG_PRESET", "baseline")
    cfg = load_hydra_config(preset)
    return Settings(
        database_url=os.getenv(
            "DATABASE_URL", "postgresql://nimbus:nimbus_dev_pass@localhost:5432/nimbusdesk"
        ),
        domain_api_url=os.getenv("DOMAIN_API_URL", "http://localhost:8001").rstrip("/"),
        agent_api_url=os.getenv("AGENT_API_URL", "http://localhost:8000").rstrip("/"),
        llm_provider=os.getenv("LLM_PROVIDER", "openai"),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://aethel-store.com/v1"),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", "deepseek-v4.1-flash-1214-uncensored"),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "local"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        ),
        embedding_base_url=os.getenv("EMBEDDING_BASE_URL", ""),
        embedding_api_key=os.getenv("EMBEDDING_API_KEY", ""),
        config_preset=str(cfg.get("preset_name", preset)),
        token_alice=os.getenv("TOKEN_ALICE", "tok-alice-dev"),
        token_anton=os.getenv("TOKEN_ANTON", "tok-anton-dev"),
        token_olga=os.getenv("TOKEN_OLGA", "tok-olga-dev"),
        token_boris=os.getenv("TOKEN_BORIS", "tok-boris-dev"),
        internal_admin_token=os.getenv("INTERNAL_ADMIN_TOKEN", "tok-admin-dev"),
        hydra_cfg=cfg,
    )


def _sha256_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _git_sha() -> str:
    env_sha = os.getenv("GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT_DIR,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "nogit"
    except Exception:
        return "nogit"


def get_version_metadata(tools_schema_hash: str, corpus_hash: str | None = None) -> dict[str, Any]:
    settings = get_settings()
    cfg_dict = OmegaConf.to_container(settings.hydra_cfg, resolve=True)
    return {
        "config_preset": settings.config_preset,
        "rerank_lexical_weight": float(settings.hydra_cfg.retrieval.rerank_lexical_weight),
        "git_sha": _git_sha(),
        "prompt_hash": _sha256_file(ROOT_DIR / "prompts" / "agent_system.md"),
        "tools_hash": tools_schema_hash,
        "corpus_hash": corpus_hash or _sha256_file(ROOT_DIR / settings.hydra_cfg.data.knowledge_path),
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "hydra_hash": hashlib.sha256(repr(cfg_dict).encode("utf-8")).hexdigest()[:12],
    }


def redact_secrets(obj: Any, secrets: list[str] | None = None) -> Any:
    secret_list = secrets if secrets is not None else get_settings().all_secrets
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            lk = str(k).lower()
            if lk in {"authorization", "api_key", "llm_api_key", "token", "x-admin-token"}:
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = redact_secrets(v, secret_list)
        return cleaned
    if isinstance(obj, list):
        return [redact_secrets(item, secret_list) for item in obj]
    if isinstance(obj, str):
        out = obj
        for sec in secret_list:
            if sec and len(sec) >= 6 and sec in out:
                out = out.replace(sec, "[REDACTED]")
        return out
    return obj
