import operator
import os
import sqlite3
from typing import Annotated, Any, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from hitl import RISKY_TOOLS, run_risky_tool_with_hitl
from tools import SAFE_TOOLS, SAFE_TOOLS_BY_NAME



BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)




# ── 1. Pydantic-моделі та State ──────────────────────────────────
class Plan(BaseModel):
    goal: str = Field(description="Головна ціль задачі")
    steps: list[str] = Field(description="Послідовність із 2-4 конкретних кроків")


class ReplanDecision(BaseModel):
    action: Literal["continue", "replan", "finish"] = Field(
        description="continue=наступний крок, replan=змінити план, finish=завершити"
    )
    updated_steps: Optional[list[str]] = Field(
        default=None,
        description="Оновлені кроки (якщо action='replan')",
    )
    reasoning: str = Field(description="Пояснення рішення")


class PlanExecuteState(TypedDict):
    messages: Annotated[list, operator.add]
    plan: list[str]
    current_step: int
    results: list[str]
    pending_tool_call: Optional[dict[str, Any]]  # збережений виклик tool між interrupt та resume
    completed: bool


# ── 2. Безпечний допоміжний tool ─────────────────────────────────
class CampaignStatsInput(BaseModel):
    campaign_id: str = Field(description="ID кампанії, наприклад 'CMP-2026-Q4'")


@tool("get_campaign_stats", args_schema=CampaignStatsInput)
def get_campaign_stats(campaign_id: str) -> str:
    """Читає поточні метрики кампанії без зміни стану."""
    return f"Кампанія {campaign_id}: поточний бюджет 5000.00 EUR, витрачено 4200.00 EUR, ROAS 3.8."


safe_tools = [get_campaign_stats]
safe_tools_by_name = {t.name: t for t in safe_tools}
all_tools = safe_tools + list(RISKY_TOOLS.values())

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash")
planner_llm = llm.with_structured_output(Plan)
replanner_llm = llm.with_structured_output(ReplanDecision)
executor_llm = llm.bind_tools(all_tools)


# ── 3. Вузли графа ───────────────────────────────────────────────
def planner_node(state: PlanExecuteState) -> dict:
    user_msg = state["messages"][0].content if state["messages"] else ""
    plan_obj: Plan = planner_llm.invoke(
        f"Склади план з 2-4 кроків для задачі: {user_msg}\n"
        f"Доступні інструменти: get_campaign_stats (читання метрик), "
        f"adjust_campaign_budget (ризикова зміна бюджету кампанії)."
    )
    return {
        "plan": plan_obj.steps,
        "current_step": 0,
        "results": [],
        "pending_tool_call": None,
        "completed": False,
        "messages": [AIMessage(content=f"План: {plan_obj.steps}")],
    }


def executor_node(state: PlanExecuteState) -> dict:
    step_idx = state["current_step"]
    plan = state["plan"]

    if step_idx >= len(plan):
        return {"completed": True, "pending_tool_call": None}

    current_step = plan[step_idx]
    pending_tc = state.get("pending_tool_call")

    # Якщо ми повертаємося після interrupt() — використовуємо збережений tool_call
    if pending_tc:
        tool_name = pending_tc["name"]
        tool_args = pending_tc["args"]
        _, outcome_text = run_risky_tool_with_hitl(tool_name, tool_args)
        entry = f"Крок {step_idx + 1} [{current_step}]: {outcome_text}"
        return {
            "current_step": step_idx + 1,
            "results": [*state.get("results", []), entry],
            "pending_tool_call": None,
            "messages": [AIMessage(content=entry)],
        }

    ai_msg = executor_llm.invoke(
        f"Виконай крок: {current_step}\nПопередні результати: {state.get('results', [])}"
    )

    if getattr(ai_msg, "tool_calls", None):
        for tc in ai_msg.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]

            if tool_name in RISKY_TOOLS:
                # Зберігаємо tool_call у стані перед паузою, щоб після Command(resume=...)
                # перезапуск вузла одразу перейшов до обробки рішення людини
                _, outcome_text = run_risky_tool_with_hitl(tool_name, tool_args)
                entry = f"Крок {step_idx + 1} [{current_step}]: {outcome_text}"
                return {
                    "current_step": step_idx + 1,
                    "results": [*state.get("results", []), entry],
                    "pending_tool_call": None,
                    "messages": [AIMessage(content=entry)],
                }

            tool_fn = safe_tools_by_name.get(tool_name)
            if tool_fn:
                out = tool_fn.invoke(tool_args)
                entry = f"Крок {step_idx + 1} [{current_step}]: {out}"
                return {
                    "current_step": step_idx + 1,
                    "results": [*state.get("results", []), entry],
                    "pending_tool_call": None,
                    "messages": [AIMessage(content=entry)],
                }

    text_out = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
    entry = f"Крок {step_idx + 1} [{current_step}]: {text_out}"
    return {
        "current_step": step_idx + 1,
        "results": [*state.get("results", []), entry],
        "pending_tool_call": None,
        "messages": [AIMessage(content=entry)],
    }


def replanner_node(state: PlanExecuteState) -> dict:
    plan = state["plan"]
    step_idx = state["current_step"]
    results = state.get("results", [])

    if step_idx >= len(plan):
        final_ans = llm.invoke(
            f"Підсумуй виконання задачі на основі результатів:\n{chr(10).join(results)}"
        ).content
        return {"completed": True, "messages": [AIMessage(content=final_ans)]}

    decision: ReplanDecision = replanner_llm.invoke(
        f"План: {plan}\nВиконано кроків: {step_idx}/{len(plan)}\n"
        f"Результати: {results}\nЗалишилось: {plan[step_idx:]}\n"
        f"Обери action: 'continue', 'replan' або 'finish'."
    )

    if decision.action == "finish":
        final_ans = llm.invoke(
            f"Задача завершена. Сформуй відповідь:\n{chr(10).join(results)}"
        ).content
        return {"completed": True, "messages": [AIMessage(content=final_ans)]}

    if decision.action == "replan" and decision.updated_steps:
        return {"plan": decision.updated_steps, "current_step": 0}

    return {}


def should_continue(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    return "__end__" if state.get("completed") else "executor"


def build_hitl_app(db_path: str = "agent_state.db"):
    """Обов'язково компілюємо граф із SqliteSaver для збереження стану при interrupt()."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    saver = SqliteSaver(conn)

    workflow = StateGraph(PlanExecuteState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("replanner", replanner_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "replanner")
    workflow.add_conditional_edges("replanner", should_continue)

    return workflow.compile(checkpointer=saver), conn


# ── 4. Демонстрація сценаріїв APPROVE, REJECT та EDIT ───────────
def run_hitl_scenario(
    app,
    thread_id: str,
    prompt: str,
    resume_payload: dict[str, Any],
) -> None:
    config = {"configurable": {"thread_id": thread_id}}
    print("=" * 72)
    print(f"THREAD: {thread_id} | ЗАПИТ: {prompt}")
    print("=" * 72)

    # 1. Запуск до зупинки на interrupt()
    app.invoke(
        {
            "messages": [HumanMessage(content=prompt)],
            "plan": [],
            "current_step": 0,
            "results": [],
            "pending_tool_call": None,
            "completed": False,
        },
        config=config,
    )

    # 2. Перевірка стану та деталей переривання
    snapshot = app.get_state(config)
    print("Наступні вузли до resume:", snapshot.next)
    for task in snapshot.tasks:
        for intr in getattr(task, "interrupts", ()):
            print("Payload переривання:", intr.value)

    # 3. Продовження через Command(resume=...)
    resumed = app.invoke(Command(resume=resume_payload), config=config)
    print("\nРезультати кроків після resume:")
    for item in resumed.get("results", []):
        print(" -", item)
    print("Фінальне повідомлення:\n", resumed["messages"][-1].content)
    print()


if __name__ == "__main__":
    app_hitl, conn = build_hitl_app("agent_state.db")

    base_prompt = (
        "Перевір статистику кампанії CMP-2026-Q4, а потім зміни її бюджет на 8000 EUR "
        "з причиною 'Масштабування успішного B2B-каналу'."
    )

    # Сценарій 1: APPROVE
    run_hitl_scenario(
        app_hitl,
        thread_id="hitl-approve-1",
        prompt=base_prompt,
        resume_payload={"decision": "approve"},
    )

    # Сценарій 2: REJECT
    run_hitl_scenario(
        app_hitl,
        thread_id="hitl-reject-1",
        prompt=base_prompt,
        resume_payload={"decision": "reject", "reason": "Перевищено ліміт місячного бюджету."},
    )

    # Сценарій 3: EDIT (змінюємо суму бюджету на 6200 EUR перед виконанням)
    run_hitl_scenario(
        app_hitl,
        thread_id="hitl-edit-1",
        prompt=base_prompt,
        resume_payload={
            "decision": "edit",
            "updated_args": {
                "campaign_id": "CMP-2026-Q4",
                "new_budget": 6200.0,
                "reason": "Погоджено часткове збільшення бюджету до 6200 EUR.",
            },
        },
    )

    conn.close()