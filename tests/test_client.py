import json

import httpx

from shopgraph.environment.client import ShoppingBenchClient


def test_client_matches_shoppingbench_http_contract():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/find_product":
            assert request.url.params["q"] == "running shoes"
            assert request.url.params["page"] == "2"
            return httpx.Response(
                200,
                json=[{"product_id": "p1", "shop_id": "s1", "price": 99}],
            )
        assert request.url.path == "/view_product_information"
        assert request.url.params["product_ids"] == "p1,p2"
        return httpx.Response(200, content=json.dumps([{"product_id": "p1"}]))

    with ShoppingBenchClient(transport=httpx.MockTransport(handler)) as client:
        assert client.find_product("running shoes", page=2)[0]["product_id"] == "p1"
        assert client.view_product_information(["p1", "p2"])[0]["product_id"] == "p1"
