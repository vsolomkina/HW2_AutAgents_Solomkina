import operator
from typing import Annotated, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# Завантажуємо змінні середовища з .env (зокрема GOOGLE_API_KEY)
load_dotenv()

# ── 1. Pydantic-моделі для Structured Outputs ───────────────────
class Plan(BaseModel):
    """Структурований план виконання задачі."""

    goal: str = Field(description="Головна ціль задачі")
    steps: list[str] = Field(
        description="Послідовність конкретних кроків (2-5 кроків) із зазначенням очікуваного tool"
    )


class ReplanDecision(BaseModel):
    """Рішення вузла replanner після виконання поточного кроку."""

    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "continue = виконати наступний крок без змін плану, "
            "replan = оновити залишкові кроки через нові дані або умови, "
            "finish = ціль уже досягнута, можна завершувати"
        )
    )
    updated_steps: Optional[list[str]] = Field(
        default=None,
        description="Новий список кроків (обов'язково заповнювати, коли action='replan')",
    )
    reasoning: str = Field(description="Коротке обґрунтування обраної дії")


# ── 2. Стан графа (State) ───────────────────────────────────────
class PlanExecuteState(TypedDict):
    """Стан виконання графа Plan-and-Execute."""

    messages: Annotated[list, operator.add]
    plan: list[str]          # список кроків плану
    current_step: int        # індекс поточного кроку (0-indexed)
    results: list[str]       # накопичені результати виконаних кроків
    completed: bool          # прапор завершення задачі


# ── 3. Tools з Pydantic-схемами ──────────────────────────────────
class SearchInput(BaseModel):
    """Схема вхідних параметрів для пошуку довідкових даних."""

    topic: str = Field(description="Тема або ключові слова для пошуку довідкових даних")


class CalculateInput(BaseModel):
    """Схема вхідних параметрів для обчислення числового виразу."""

    expression: str = Field(
        description="Математичний вираз, наприклад '(120000 - 85000) / 85000 * 100'"
    )


class ConversionInput(BaseModel):
    """Схема вхідних параметрів для розрахунку win rate."""

    leads: int = Field(gt=0, description="Кількість лідів")
    deals: int = Field(ge=0, description="Кількість закритих угод")


class SummaryInput(BaseModel):
    """Схема вхідних параметрів для форматування підсумкової довідки."""

    title: str = Field(description="Заголовок короткого звіту")
    bullet_points: list[str] = Field(description="Ключові тези для підсумку")


@tool("search_benchmarks", args_schema=SearchInput)
def search_benchmarks(topic: str) -> str:
    """Шукає довідкові галузеві показники та метрики за темою."""
    benchmarks = {
        "b2b conversion": "Середня конверсія MQL->SQL у складному B2B становить 14%, цикл угоди — 90-180 днів.",
        "pipeline growth": "Типовий квартальний приріст pipeline для зрілого B2B-сегменту — 12%-18%.",
        "cloud costs": "Середня економія при оптимізації інференсу та кешування становить 25%-40%.",
    }
    key = topic.lower().strip()
    for k, v in benchmarks.items():
        if k in key:
            return f"[{topic}]: {v}"
    return f"[{topic}]: Довідкові дані знайдено — рекомендовано перевірити фактичні метрики розрахунком."


@tool("calculate_metric", args_schema=CalculateInput)
def calculate_metric(expression: str) -> str:
    """Обчислює числовий вираз або відсоткову зміну."""
    allowed_chars = set("0123456789+-*/(). %")
    if not set(expression).issubset(allowed_chars):
        return "Помилка: вираз містить недопустимі символи."
    try:
        value = eval(expression, {"__builtins__": {}}, {})
        return f"{round(float(value), 2)}"
    except Exception as exc:
        return f"Помилка обчислення: {exc}"


@tool("calculate_win_rate", args_schema=ConversionInput)
def calculate_win_rate(leads: int, deals: int) -> str:
    """Обчислює коефіцієнт конверсії (win rate у %) на основі кількості лідів та угод."""
    if deals > leads:
        return "Помилка: кількість угод не може перевищувати кількість лідів."
    rate = (deals / leads) * 100
    return f"Win rate: {rate:.2f}% ({deals}/{leads})"


@tool("format_brief", args_schema=SummaryInput)
def format_brief(title: str, bullet_points: list[str]) -> str:
    """Форматує структуровану підсумкову довідку з ключових тез."""
    bullets = "\n".join(f"- {item}" for item in bullet_points)
    return f"### {title}\n{bullets}"


tools = [search_benchmarks, calculate_metric, calculate_win_rate, format_brief]
tools_by_name = {t.name: t for t in tools}


# ── 4. Ініціалізація LLM та Structured Outputs ──────────────────
# Для Gemini 3 температуру залишаємо за замовчуванням (1.0)
llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    timeout=30,
    max_retries=1,
)
planner_llm = llm.with_structured_output(Plan)
replanner_llm = llm.with_structured_output(ReplanDecision)
executor_llm = llm.bind_tools(tools)


# ── 5. Допоміжні функції та вузли графа ──────────────────────────
def _extract_text(content) -> str:
    """Повертає чистий текст незалежно від того, чи content є рядком, чи списком блоків."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(block["text"])
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def planner_node(state: PlanExecuteState) -> dict:
    """Генерує початковий список кроків через structured output (Plan)."""
    print("-> [planner] Формую план...", flush=True)
    user_message = state["messages"][0].content if state["messages"] else ""
    tool_descriptions = "\n".join(f"- {t.name}: {t.description}" for t in tools)

    prompt = (
        f"Склади покроковий план для задачі користувача.\n"
        f"Задача: {user_message}\n\n"
        f"Доступні інструменти:\n{tool_descriptions}\n\n"
        f"Вимоги:\n"
        f"1. Зроби 2-5 конкретних кроків.\n"
        f"2. У кожному кроці явно вкажи опис дії та очікуваний інструмент (наприклад, [calculate_metric])."
    )
    plan_obj: Plan = planner_llm.invoke(prompt)

    return {
        "plan": plan_obj.steps,
        "current_step": 0,
        "results": [],
        "completed": False,
        "messages": [
            AIMessage(content=f"Ціль: {plan_obj.goal}\nПлан: {plan_obj.steps}")
        ],
    }


def executor_node(state: PlanExecuteState) -> dict:
    """Виконує один поточний крок плану та оновлює індекс і результати."""
    step_idx = state["current_step"]
    plan = state["plan"]

    if step_idx >= len(plan):
        return {"completed": True}

    current_step = plan[step_idx]
    print(f"-> [executor] Виконую крок {step_idx + 1}/{len(plan)}: {current_step}", flush=True)

    prompt = (
        f"Виконай поточний крок плану: {current_step}\n"
        f"Попередні результати:\n{chr(10).join(state['results']) or 'Ще немає'}\n"
        f"За потреби виклич відповідний інструмент і дай короткий точний результат."
    )
    ai_msg = executor_llm.invoke(prompt)

    step_output = _extract_text(ai_msg.content)

    # Якщо модель сформувала tool_calls — послідовно виконуємо інструменти
    if getattr(ai_msg, "tool_calls", None):
        tool_outputs = []
        for tc in ai_msg.tool_calls:
            tool_fn = tools_by_name.get(tc["name"])
            if tool_fn:
                out = tool_fn.invoke(tc["args"])
                tool_outputs.append(f"{tc['name']}({tc['args']}) -> {out}")
        if tool_outputs:
            step_output = " | ".join(tool_outputs)

    formatted_result = f"Крок {step_idx + 1} ({current_step}): {step_output}"
    return {
        "current_step": step_idx + 1,
        "results": [*state["results"], formatted_result],
        "messages": [AIMessage(content=formatted_result)],
    }


def replanner_node(state: PlanExecuteState) -> dict:
    """Аналізує результати та вирішує: continue, replan або finish."""
    print("-> [replanner] Оцінюю прогрес...", flush=True)
    plan = state["plan"]
    step_idx = state["current_step"]
    results = state["results"]

    # Якщо всі кроки плану вже пройдено — завершуємо виконання
    if step_idx >= len(plan):
        final_prompt = (
            f"Усі кроки плану виконано. Сформуй лаконічну фінальну відповідь користувачу.\n"
            f"Результати:\n{chr(10).join(results)}"
        )
        final_answer = _extract_text(llm.invoke(final_prompt).content)
        return {
            "completed": True,
            "messages": [AIMessage(content=final_answer)],
        }

    remaining_steps = plan[step_idx:]
    prompt = (
        f"Ти — replanner. Оціни прогрес і обери дію: 'continue', 'replan' або 'finish'.\n"
        f"Повний план: {plan}\n"
        f"Виконано кроків: {step_idx} з {len(plan)}\n"
        f"Отримані результати:\n{chr(10).join(results)}\n"
        f"Залишкові кроки: {remaining_steps}\n\n"
        f"Якщо потрібні інші кроки через проміжні дані — обери 'replan' і задай updated_steps. "
        f"Якщо відповідь уже повна — обери 'finish'."
    )
    decision: ReplanDecision = replanner_llm.invoke(prompt)

    if decision.action == "finish":
        summary_prompt = (
            f"Задача завершена достроково або за планом. Сформуй фінальну відповідь.\n"
            f"Обґрунтування: {decision.reasoning}\n"
            f"Результати:\n{chr(10).join(results)}"
        )
        final_text = _extract_text(llm.invoke(summary_prompt).content)
        return {
            "completed": True,
            "messages": [AIMessage(content=final_text)],
        }

    if decision.action == "replan" and decision.updated_steps:
        return {
            "plan": decision.updated_steps,
            "current_step": 0,
            "messages": [
                AIMessage(
                    content=f"Перепланування ({decision.reasoning}): {decision.updated_steps}"
                )
            ],
        }

    return {
        "messages": [AIMessage(content=f"Продовжуємо план: {decision.reasoning}")]
    }


def route_after_replanner(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    """Маршрутизує виконання назад у executor або завершує граф."""
    if state.get("completed"):
        return "__end__"
    return "executor"


# ── 6. Побудова та компіляція графа ──────────────────────────────
workflow = StateGraph(PlanExecuteState)
workflow.add_node("planner", planner_node)
workflow.add_node("executor", executor_node)
workflow.add_node("replanner", replanner_node)

workflow.add_edge(START, "planner")
workflow.add_edge("planner", "executor")
workflow.add_edge("executor", "replanner")
workflow.add_conditional_edges("replanner", route_after_replanner)

app = workflow.compile()


# ── 7. Демонстрація на 3 прикладах різної складності ────────────
def run_demo(title: str, query: str) -> None:
    """Запускає граф для заданого запиту та виводить підсумковий стан."""
    print("=" * 72, flush=True)
    print(f"ПРИКЛАД: {title}", flush=True)
    print(f"ЗАПИТ: {query}", flush=True)
    print("=" * 72, flush=True)

    initial_state: PlanExecuteState = {
        "messages": [HumanMessage(content=query)],
        "plan": [],
        "current_step": 0,
        "results": [],
        "completed": False,
    }

    final_state = app.invoke(initial_state, config={"recursion_limit": 25})
    print("\n--- ФІНАЛЬНИЙ СТАН ---", flush=True)
    print("План:", final_state.get("plan"), flush=True)
    print("Виконано кроків:", final_state.get("current_step"), flush=True)
    print("Completed:", final_state.get("completed"), flush=True)
    print(
        "Фінальне повідомлення:\n",
        _extract_text(final_state["messages"][-1].content),
        flush=True,
    )
    print(flush=True)


if __name__ == "__main__":
    run_demo(
        "1. Конверсія угод (2-3 кроки)",
        "Порахуй win rate для 250 лідів і 38 угод та сформуй короткий підсумок.",
    )

    run_demo(
        "2. Порівняння з бенчмарком B2B conversion (3-4 кроки)",
        "Знайди B2B conversion benchmark, обчисли фактичну конверсію для 400 лідів і 72 угод, "
        "порахуй різницю у відсоткових пунктах і підготуй коротку довідку.",
    )

    run_demo(
        "3. Адаптивне планування та оптимізація витрат (4 кроки)",
        "Перевір дані щодо cloud costs, обчисли економію при бюджеті $18,000 і скороченні на 30%, "
        "а потім оформи короткий висновок для керівництва.",
    )
