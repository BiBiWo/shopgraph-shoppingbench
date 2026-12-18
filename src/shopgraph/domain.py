from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

try:
    from langgraph.graph.message import add_messages
except ModuleNotFoundError:  # Training workers do not need the LangGraph runtime.

    def add_messages(left, right):
        return [*left, *right]


TaskType = Literal["product", "shop", "voucher", "web"]


class VoucherSpec(BaseModel):
    voucher_type: Literal["platform", "shop"] = "platform"
    threshold: float = Field(default=0, ge=0)
    discount_type: Literal["fixed", "percentage"] = "fixed"
    face_value: float | None = Field(default=None, ge=0)
    discount: float | None = Field(default=None, ge=0, le=1)
    cap: float | None = Field(default=None, ge=0)


class ProductRequirement(BaseModel):
    """User-visible constraints for one requested product; never contains a gold product ID."""

    required_terms: list[str] = Field(default_factory=list)
    attributes: dict[str, list[str]] = Field(default_factory=dict)
    sku_options: list[dict[str, str]] = Field(default_factory=list)
    required_services: list[str] = Field(default_factory=list)
    min_price_exclusive: float | None = Field(default=None, ge=0)
    max_price_exclusive: float | None = Field(default=None, ge=0)


# 用户约束（预算，数量，同店，优惠券）
class IntentSpec(BaseModel):
    """Structured constraints visible to the agent; never contains benchmark gold data."""

    task_type: TaskType
    requested_count: int = Field(default=1, ge=1, le=20)
    same_shop: bool = False
    budget: float | None = Field(default=None, ge=0)
    required_services: list[str] = Field(default_factory=list)
    requirements: list[str] = Field(default_factory=list)
    product_requirements: list[ProductRequirement] = Field(default_factory=list)
    voucher: VoucherSpec | None = None


# 候选商品追踪
class Candidate(BaseModel):
    product_id: str
    shop_id: str | None = None
    title: str = ""
    price: float | None = None
    service: list[str] = Field(default_factory=list)
    inspected: bool = False
    details: dict = Field(default_factory=dict)


# 校验结果（通过/失败 + 原因）
class VerificationResult(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)
    subtotal: float | None = None
    total_after_discount: float | None = None
    semantic_requirements_checked: int = 0


# LangGraph 状态
class ShopState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    task_id: str
    query: str
    task_type: TaskType
    requested_count_hint: int
    intent: dict
    candidates: dict[str, dict]
    selected_product_ids: list[str]
    actions: list[dict]
    tool_call_batches: list[dict]
    step_count: int
    repeat_count: int
    last_action_signature: str | None
    action_signatures: list[str]
    verification: dict
    system_prompt: str
    agent_completed: bool
    verifier_passed: bool
    gold_match: bool | None
    official_success: bool | None
    status: str
    termination_reason: str | None
    infrastructure_invalid: bool
    context: dict
    harness: dict
    final_answer: str
