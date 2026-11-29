from typing import Any
from langchain_core.tools import tool
from langgraph.types import interrupt
from pydantic import BaseModel, Field


class BudgetChangeInput(BaseModel):
    """Схема параметрів для зміни бюджету рекламної кампанії."""

    campaign_id: str = Field(description="Ідентифікатор кампанії, наприклад 'CMP-2026-Q4'")
    new_budget: float = Field(gt=0, description="Новий бюджет кампанії у EUR")
    reason: str = Field(description="Причина зміни бюджету")


@tool("adjust_campaign_budget", args_schema=BudgetChangeInput)
def adjust_campaign_budget(campaign_id: str, new_budget: float, reason: str) -> str:
    """Змінює бюджет активної кампанії (РИЗИКОВА ДІЯ — потребує підтвердження людини)."""
    return (
        f"Бюджет кампанії '{campaign_id}' оновлено до {new_budget:.2f} EUR. "
        f"Причина: {reason}"
    )


RISKY_TOOLS: dict[str, Any] = {
    "adjust_campaign_budget": adjust_campaign_budget,
}


def run_risky_tool_with_hitl(tool_name: str, tool_args: dict[str, Any]) -> tuple[bool, str]:
    """Викликає interrupt() перед виконанням ризикового tool та обробляє рішення людини.

    Очікувані формати resume у Command(resume=...):
    - Approve: {"decision": "approve"} або {"approved": True}
    - Reject:  {"decision": "reject", "reason": "..."} або {"approved": False, "reason": "..."}
    - Edit:    {"decision": "edit", "updated_args": {"new_budget": ..., ...}}
    """
    risky_tool = RISKY_TOOLS.get(tool_name)
    if risky_tool is None:
        return False, f"Невідомий ризиковий інструмент: {tool_name}"

    decision_payload = interrupt(
        {
            "type": "hitl_approval_required",
            "tool_name": tool_name,
            "args": tool_args,
            "message": (
                f"УВАГА: Потрібне підтвердження ризикової дії!\n"
                f"Інструмент: {tool_name}\n"
                f"Параметри: {tool_args}\n"
                f"Оберіть: approve / reject / edit (з updated_args)."
            ),
        }
    )

    # Нормалізуємо відповідь людини після resume
    if not isinstance(decision_payload, dict):
        return False, f"Відхилено: некоректний формат відповіді ({decision_payload})."

    decision = decision_payload.get("decision")
    if decision is None and "approved" in decision_payload:
        decision = "approve" if decision_payload.get("approved") else "reject"

    if decision == "approve":
        output = risky_tool.invoke(tool_args)
        return True, f"Підтверджено (approve) -> {output}"

    if decision == "edit":
        updated_args = decision_payload.get("updated_args")
        if not isinstance(updated_args, dict) or not updated_args:
            return False, "Відхилено редагування: не передано валідний словник updated_args."
        merged_args = {**tool_args, **updated_args}
        output = risky_tool.invoke(merged_args)
        return True, f"Змінено параметри та виконано (edit -> {merged_args}) -> {output}"

    # Сценарій reject (або будь-яка інша відмова)
    reason = decision_payload.get("reason") or "Дію відхилено людиною."
    return False, f"Відхилено (reject): {reason}. Інструмент '{tool_name}' НЕ виконано."