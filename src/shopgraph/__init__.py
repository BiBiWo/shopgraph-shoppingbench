"""Constraint-aware LangGraph agent for ShoppingBench."""

__all__ = ["ShopGraph", "build_shop_graph"]


def __getattr__(name):
    if name in __all__:
        from shopgraph.agent.graph import ShopGraph, build_shop_graph

        return {"ShopGraph": ShopGraph, "build_shop_graph": build_shop_graph}[name]
    raise AttributeError(name)
