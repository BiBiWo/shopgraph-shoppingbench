from __future__ import annotations

import os
import shutil
from pathlib import Path

import httpx

_PLACEHOLDERS = {"", "replace-me", "your-api-key", "not-set", "..."}


def _credential_is_configured(name: str) -> bool:
    return os.getenv(name, "").strip().lower() not in _PLACEHOLDERS


def _product_data_status(root: Path | None) -> str:
    if root is None:
        return "not_checked"
    archive = root / "resources/documents.jsonl.gz"
    expanded = root / "resources/documents.jsonl"
    if expanded.is_file() and expanded.stat().st_size > 1_000_000:
        return "expanded"
    if not archive.is_file():
        return "missing"
    prefix = archive.read_bytes()[:64]
    if prefix.startswith(b"version https://git-lfs.github.com/spec"):
        return "git_lfs_pointer"
    return "archive"


def environment_status(base_url: str, shoppingbench_root: Path | None = None) -> dict:
    search_online = False
    search_error = None
    try:
        response = httpx.get(base_url.rstrip("/") + "/", timeout=2, trust_env=False)
        response.raise_for_status()
        search_online = True
    except httpx.HTTPError as exc:
        search_error = exc.__class__.__name__

    root = shoppingbench_root.resolve() if shoppingbench_root else None
    bundled_java = root / ".conda-env/bin/java" if root else None
    api_key_env = os.getenv("MODEL_API_KEY_ENV", "SJTU_API_KEY")
    status = {
        "model_api_key_env": api_key_env,
        "model_api_key": _credential_is_configured(api_key_env),
        "model_base_url": os.getenv(
            "MODEL_BASE_URL", "https://models.sjtu.edu.cn/api/v1"
        ),
        "serper_api_key": _credential_is_configured("SERPER_API_KEY"),
        "shoppingbench_search_online": search_online,
        "shoppingbench_search_error": search_error,
        "java": shutil.which("java") is not None or bool(bundled_java and bundled_java.is_file()),
        "shoppingbench_root": str(root) if root else None,
        "shoppingbench_source": bool(root and (root / "src/search_engine/server.py").is_file()),
        "product_data": _product_data_status(root),
        "search_index": bool(root and (root / "indexes").is_dir()),
    }
    status["ready_for_product_tasks"] = status["model_api_key"] and search_online
    status["ready_for_web_tasks"] = status["ready_for_product_tasks"] and status["serper_api_key"]
    return status
