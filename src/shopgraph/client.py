from __future__ import annotations

from typing import Any, Self

import httpx


class ShoppingBenchError(RuntimeError):
    pass


class ShoppingBenchClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:5631",
        *,
        timeout: float = 60,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout, transport=transport, trust_env=False)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _get(self, path: str, params: dict[str, Any]) -> list[dict]:
        try:
            response = self._client.get(f"{self.base_url}{path}", params=params)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ShoppingBenchError(f"ShoppingBench request failed: {exc}") from exc
        if not isinstance(payload, list):
            raise ShoppingBenchError("ShoppingBench returned a non-list payload")
        return payload

    def find_product(
        self,
        q: str,
        page: int = 1,
        shop_id: str | None = None,
        price: str | None = None,
        sort: str | None = None,
        service: str | None = None,
    ) -> list[dict]:
        if not q.strip():
            raise ValueError("q must not be empty")
        if not 1 <= int(page) <= 5:
            raise ValueError("page must be between 1 and 5")
        params = {
            "q": q,
            "page": int(page),
            "shop_id": shop_id,
            "price": price,
            "sort": None if sort == "default" else sort,
            "service": None if service == "default" else service,
        }
        return self._get("/find_product", {k: v for k, v in params.items() if v is not None})

    def view_product_information(self, product_ids: list[str] | str) -> list[dict]:
        value = product_ids if isinstance(product_ids, str) else ",".join(product_ids)
        if not value.strip():
            raise ValueError("product_ids must not be empty")
        return self._get("/view_product_information", {"product_ids": value})
