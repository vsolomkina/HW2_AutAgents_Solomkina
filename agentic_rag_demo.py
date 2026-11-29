import operator
import os
from typing import Annotated, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from knowledge import knowledge_collection, search_knowledge



BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)



# ── Pydantic-схеми та State ──────────────────────────────────────
class Plan(BaseModel):
    goal: str = Field(description="Головна ціль задачі")
    steps: list[str] = Field(description="Список із 2-4 конкретних кроків виконання")


class ReplanDecision(BaseModel):
    action: Literal["continue", "replan", "finish"] = Field(
        description="continue=наступний крок, replan=оновити план, finish=завершити"
    )
    updated_steps: Optional[list[str]] = Field(
        default=None,
        description="Оновлений список кроків при action='replan'",
    )
    reasoning: str = Field(description="Коротке пояснення рішення")


class PlanExecuteState(TypedDict):
    messages: Annotated[list, operator.add]
    plan: list[str]
    current_step: int
    results: list[str]
    tool_calls_log: Annotated[list[str], operator.add]
    completed: bool


class CalcInput(BaseModel):
    expression: str = Field(description="Математичний вираз, наприклад '(100000 - 72000) / 100000 * 100'")


@tool("calculate_metric", args_schema=CalcInput)
def calculate_metric(expression: str) -> str:
    """Обчислює числовий вираз або відсотки. Використовуйте для математики та розрахунків."""
    allowed = set("0123456789+-*/(). %")
    if not set(expression).issubset(allowed):
        return "Помилка: недопустимі символи."
    try:
        return str(round(float(eval(expression, {"__builtins__": {}}, {})), 2))
    except Exception as exc:
        return f"Помилка обчислення: {exc}"


tools = [search_knowledge, calculate_metric]
tools_by_name = {t.name: t for t in tools}

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash")
planner_llm = llm.with_structured_output(Plan)
replanner_llm = llm.with_structured_output(ReplanDecision)
executor_llm = llm.bind_tools(tools)


def planner_node(state: PlanExecuteState) -> dict:
    user_msg = state["messages"][0].content if state["messages"] else ""
    plan_obj: Plan = planner_llm.invoke(
        f"Склади план з 2-4 кроків для задачі: {user_msg}\n"
        f"Доступні tools: search_knowledge (довідкові правила/знання з ChromaDB), calculate_metric (обчислення)."
    )
    return {
        "plan": plan_obj.steps,
        "current_step": 0,
        "results": [],
        "tool_calls_log": [],
        "completed": False,
        "messages": [AIMessage(content=f"План: {plan_obj.steps}")],
    }


def executor_node(state: PlanExecuteState) -> dict:
    step_idx = state["current_step"]
    plan = state["plan"]
    if step_idx >= len(plan):
        return {"completed": True}

    current_step = plan[step_idx]
    ai_msg = executor_llm.invoke(
        f"Виконай крок: {current_step}\nПопередні результати: {state.get('results', [])}"
    )

    output = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
    used_tools: list[str] = []

    if getattr(ai_msg, "tool_calls", None):
        for tc in ai_msg.tool_calls:
            tool_name = tc["name"]
            used_tools.append(tool_name)
            tool_fn = tools_by_name.get(tool_name)
            if tool_fn:
                output = tool_fn.invoke(tc["args"])

    step_record = f"Крок {step_idx + 1} [{current_step}]: {output}"
    return {
        "current_step": step_idx + 1,
        "results": [*state.get("results", []), step_record],
        "tool_calls_log": used_tools,
        "messages": [AIMessage(content=step_record)],
    }


def replanner_node(state: PlanExecuteState) -> dict:
    plan = state["plan"]
    step_idx = state["current_step"]
    results = state.get("results", [])

    if step_idx >= len(plan):
        ans = llm.invoke(
            f"Сформуй фінальну відповідь на основі результатів:\n{chr(10).join(results)}"
        ).content
        return {"completed": True, "messages": [AIMessage(content=ans)]}

    decision: ReplanDecision = replanner_llm.invoke(
        f"План: {plan}\nКроків виконано: {step_idx}/{len(plan)}\n"
        f"Результати: {results}\nЗалишилось: {plan[step_idx:]}\n"
        f"Обери action: 'continue', 'replan' або 'finish'."
    )
    if decision.action == "finish":
        ans = llm.invoke(
            f"Задача виконана. Сформуй відповідь:\n{chr(10).join(results)}"
        ).content
        return {"completed": True, "messages": [AIMessage(content=ans)]}
    if decision.action == "replan" and decision.updated_steps:
        return {"plan": decision.updated_steps, "current_step": 0}
    return {}


def router(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    return "__end__" if state.get("completed") else "executor"


workflow = StateGraph(PlanExecuteState)
workflow.add_node("planner", planner_node)
workflow.add_node("executor", executor_node)
workflow.add_node("replanner", replanner_node)

workflow.add_edge(START, "planner")
workflow.add_edge("planner", "executor")
workflow.add_edge("executor", "replanner")
workflow.add_conditional_edges("replanner", router)

app = workflow.compile()


def run_case(title: str, query: str) -> None:
    print("=" * 70)
    print(f"{title}\nЗапит: {query}")
    print("=" * 70)
    out = app.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "plan": [],
            "current_step": 0,
            "results": [],
            "tool_calls_log": [],
            "completed": False,
        }
    )
    print("Викликані tools:", out.get("tool_calls_log"))
    print("Фінальна відповідь:\n", out["messages"][-1].content)
    print()


if __name__ == "__main__":
    print(f"Документів у базі знань: {knowledge_collection.count()}")

    # Сценарій А: агент має звернутися до search_knowledge (ChromaDB)
    run_case(
        "Сценарій А — Довідкові правила з бази знань (очікуємо search_knowledge)",
        "Які правила GDPR діють для передачі даних у LLM і як влаштована атрибуція лідів у CRM?",
    )

    # Сценарій Б: агент має використати calculate_metric без потреби в базі знань
    run_case(
        "Сценарій Б — Чисті обчислення (очікуємо calculate_metric без search_knowledge)",
        "Обчисли (150000 - 112500) / 150000 * 100 та (450 * 0.14).",
    )