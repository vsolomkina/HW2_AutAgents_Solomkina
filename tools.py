"""Інструменти з Pydantic-схемами для безпечних операцій та розрахунків."""

from langchain_core.tools import tool
from pydantic import BaseModel, Field


class CalculateExpressionInput(BaseModel):
    """Схема вхідних даних для обчислення числового виразу."""

    expression: str = Field(
        description="Арифметичний вираз, наприклад '(150000 - 112500) / 150000 * 100'"
    )


class WinRateInput(BaseModel):
    """Схема вхідних даних для розрахунку конверсії (win rate)."""

    leads: int = Field(gt=0, description="Загальна кількість лідів (> 0)")
    deals: int = Field(ge=0, description="Кількість закритих угод (>= 0)")


class CampaignStatsInput(BaseModel):
    """Схема вхідних даних для читання статистики кампанії."""

    campaign_id: str = Field(
        description="Ідентифікатор кампанії, наприклад 'CMP-2026-Q4'"
    )


class BriefSummaryInput(BaseModel):
    """Схема вхідних даних для форматування підсумкової довідки."""

    title: str = Field(description="Заголовок короткого звіту")
    points: list[str] = Field(description="Список ключових тез для звіту")


@tool("calculate_expression", args_schema=CalculateExpressionInput)
def calculate_expression(expression: str) -> str:
    """Обчислює числовий вираз або відсоткову зміну."""
    allowed_chars = set("0123456789+-*/(). %")
    if not set(expression).issubset(allowed_chars):
        return "Помилка: вираз містить недопустимі символи."
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(round(float(result), 2))
    except Exception as exc:
        return f"Помилка обчислення: {exc}"


@tool("calculate_win_rate", args_schema=WinRateInput)
def calculate_win_rate(leads: int, deals: int) -> str:
    """Обчислює коефіцієнт конверсії (win rate у %) на основі лідів та угод."""
    if deals > leads:
        return "Помилка: кількість угод не може перевищувати кількість лідів."
    rate = (deals / leads) * 100
    return f"Win rate: {rate:.2f}% ({deals} із {leads})"


@tool("get_campaign_stats", args_schema=CampaignStatsInput)
def get_campaign_stats(campaign_id: str) -> str:
    """Повертає поточні метрики рекламної кампанії без зміни стану."""
    return (
        f"Кампанія {campaign_id}: поточний бюджет 5000.00 EUR, "
        f"витрачено 4200.00 EUR, ROAS 3.8."
    )


@tool("format_brief", args_schema=BriefSummaryInput)
def format_brief(title: str, points: list[str]) -> str:
    """Форматує структуровану підсумкову довідку з переліку тез."""
    formatted_points = "\n".join(f"- {point}" for point in points)
    return f"### {title}\n{formatted_points}"


SAFE_TOOLS = [
    calculate_expression,
    calculate_win_rate,
    get_campaign_stats,
    format_brief,
]
SAFE_TOOLS_BY_NAME = {t.name: t for t in SAFE_TOOLS}

