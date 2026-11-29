import operator
import sqlite3
from typing import Annotated, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

import os
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))



# ── 1. Pydantic-моделі для Structured Outputs ───────────────────
class Plan(BaseModel):
    """План виконання задачі."""

    goal: str = Field(description="Головна ціль задачі")
    steps: list[str] = Field(
        description="Послідовність конкретних кроків (3-5 кроків) для досягнення цілі"
    )


class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="continue=наступний крок, replan=оновити план, finish=завершити"
    )
    updated_steps: Optional[list[str]] = Field(
        default=None,
        description="Оновлений список кроків (якщо action='replan')",
    )
    reasoning: str = Field(description="Пояснення рішення")


# ── 2. Стан графа з лімітом кроків max_steps ────────────────────
class PlanExecuteState(TypedDict):
    messages: Annotated[list, operator.add]
    plan: list[str]
    current_step: int
    max_steps: Optional[int]  # ліміт кроків для контрольованої зупинки / відновлення
    results: list[str]
    completed: bool


# ── 3. Інструменти ───────────────────────────────────────────────
@tool
def search_info(query: str) -> str:
    """Пошук довідкової інформації за запитом."""
    return f"Довідкові дані для '{query}': знайдено базові параметри та рекомендації."


@tool
def calculate_metric(expression: str) -> str:
    """Обчислює числовий вираз."""
    allowed_chars = set("0123456789+-*/(). %")
    if not set(expression).issubset(allowed_chars):
        return "Помилка: недопустимі символи у виразі."
    try:
        return str(round(float(eval(expression, {"__builtins__": {}}, {})), 2))
    except Exception as exc:
        return f"Помилка: {exc}"


tools = [search_info, calculate_metric]
tools_by_name = {t.name: t for t in tools}


# ── 4. LLM та Structured Outputs ─────────────────────────────────
llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash")
planner_llm = llm.with_structured_output(Plan)
replanner_llm = llm.with_structured_output(ReplanDecision)
executor_llm = llm.bind_tools(tools)

from dotenv import load_dotenv

load_dotenv()



# ── 5. Вузли графа ───────────────────────────────────────────────
def planner_node(state: PlanExecuteState) -> dict:
    """Генерує план із 3-5 кроків."""
    user_msg = state["messages"][0].content if state["messages"] else ""
    plan_obj: Plan = planner_llm.invoke(
        f"Склади план з 3-5 кроків для задачі: {user_msg}"
    )
    return {
        "plan": plan_obj.steps,
        "current_step": 0,
        "results": [],
        "completed": False,
        "messages": [AIMessage(content=f"Сформовано план ({len(plan_obj.steps)} кроків): {plan_obj.steps}")],
    }


def executor_node(state: PlanExecuteState) -> dict:
    """Виконує один поточний крок плану."""
    step_idx = state["current_step"]
    plan = state["plan"]

    if step_idx >= len(plan):
        return {"completed": True}

    current_step = plan[step_idx]
    ai_msg = executor_llm.invoke(
        f"Виконай крок: {current_step}\nПопередні результати: {state.get('results', [])}"
    )
    output = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)

    if getattr(ai_msg, "tool_calls", None):
        for tc in ai_msg.tool_calls:
            tool_fn = tools_by_name.get(tc["name"])
            if tool_fn:
                output = f"{tc['name']} -> {tool_fn.invoke(tc['args'])}"

    entry = f"Крок {step_idx + 1} [{current_step}]: {output}"
    return {
        "current_step": step_idx + 1,
        "results": [*state.get("results", []), entry],
        "messages": [AIMessage(content=entry)],
    }


def replanner_node(state: PlanExecuteState) -> dict:
    """Вирішує: продовжити, перепланувати чи завершити (з урахуванням max_steps)."""
    plan = state["plan"]
    step_idx = state["current_step"]
    results = state.get("results", [])
    max_steps = state.get("max_steps")

    # Якщо всі кроки виконано — завершуємо
    if step_idx >= len(plan):
        return {"completed": True, "messages": [AIMessage(content="Усі кроки плану виконано.")]}

    # Якщо задано max_steps і досягнуто ліміту — ставимо виконання на паузу без completed=True
    if max_steps is not None and step_idx >= max_steps:
        return {
            "completed": False,
            "messages": [
                AIMessage(
                    content=f"Пауза після {step_idx} кроків (досягнуто max_steps={max_steps}). Стан збережено у SQLite."
                )
            ],
        }

    decision: ReplanDecision = replanner_llm.invoke(
        f"План: {plan}\nВиконано кроків: {step_idx}/{len(plan)}\n"
        f"Результати: {results}\nЗалишилось: {plan[step_idx:]}\n"
        f"Обери action: 'continue', 'replan' або 'finish'."
    )

    if decision.action == "finish":
        return {"completed": True, "messages": [AIMessage(content=f"Завершено: {decision.reasoning}")]}
    if decision.action == "replan" and decision.updated_steps:
        return {
            "plan": decision.updated_steps,
            "current_step": 0,
            "messages": [AIMessage(content=f"Оновлено план: {decision.updated_steps}")],
        }
    return {}


def should_continue(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    """Зупиняє граф при completed=True або при досягненні max_steps."""
    if state.get("completed"):
        return "__end__"
    max_steps = state.get("max_steps")
    if max_steps is not None and state.get("current_step", 0) >= max_steps:
        return "__end__"
    return "executor"


def build_app(db_path: str = "agent_state.db"):
    """Створює і повертає скомпільований граф із файловим SqliteSaver."""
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


# ── 6. Демонстрація: пауза -> відновлення -> ізоляція thread_id ─
if __name__ == "__main__":
    DB_FILE = "agent_state.db"
    thread_1_config = {"configurable": {"thread_id": "1"}}
    thread_2_config = {"configurable": {"thread_id": "2"}}

    # ЕТАП 1: Перший запуск з thread_id="1" і зупинкою після 1-го кроку (max_steps=1)
    app_run_1, conn_1 = build_app(DB_FILE)
    print("=== 1. Перший запуск (thread_id='1', max_steps=1) ===")
    state_after_pause = app_run_1.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Підготуй план оптимізації маркетингового бюджету 100000 на 4 кроки."
                )
            ],
            "plan": [],
            "current_step": 0,
            "max_steps": 1,
            "results": [],
            "completed": False,
        },
        config=thread_1_config,
    )
    print("Поточний крок після паузи:", state_after_pause["current_step"])
    print("План:", state_after_pause["plan"])
    print("Виконані результати:", state_after_pause["results"])
    conn_1.close()  # імітуємо завершення/перезапуск процесу

    # ЕТАП 2: Нове підключення до БД і продовження з того самого thread_id="1"
    app_run_2, conn_2 = build_app(DB_FILE)
    print("\n=== 2. Відновлення стану та продовження (thread_id='1', max_steps=None) ===")
    restored = app_run_2.get_state(thread_1_config)
    print("Відновлений крок до продовження:", restored.values.get("current_step"))
    print("Відновлені результати до продовження:", restored.values.get("results"))

    # Знімаємо обмеження max_steps і передаємо None для полів з перезаписом,
    # щоб граф продовжив з поточного checkpoint без перезапуску planner
    resumed_state = app_run_2.invoke(
        {"max_steps": None},
        config=thread_1_config,
    )
    print("Крок після завершення:", resumed_state["current_step"])
    print("Completed:", resumed_state["completed"])
    print("Усього виконаних кроків у results:", len(resumed_state["results"]))

    # ЕТАП 3: Незалежний thread_id="2" не має стану thread_id="1"
    print("\n=== 3. Перевірка незалежності thread_id='2' ===")
    state_thread_2 = app_run_2.get_state(thread_2_config)
    print("Значення стану для thread_id='2' до запуску:", state_thread_2.values)

    app_run_2.invoke(
        {
            "messages": [HumanMessage(content="Склади короткий план запуску нового продукту.")],
            "plan": [],
            "current_step": 0,
            "max_steps": 1,
            "results": [],
            "completed": False,
        },
        config=thread_2_config,
    )
    print("Крок у thread_id='2':", app_run_2.get_state(thread_2_config).values.get("current_step"))
    print("Крок у thread_id='1' (не змінився):", app_run_2.get_state(thread_1_config).values.get("current_step"))
    conn_2.close()