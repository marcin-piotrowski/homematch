"""Question catalogue for the interactive HomeMatch CLI experience."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from .preferences_schemas import BudgetRange


Parser = Callable[[str], object]


@dataclass(frozen=True)
class PreferenceQuestion:
    """Definition of a single interactive prompt."""

    key: str
    prompt: str
    parser: Parser
    optional: bool = True
    help_text: Optional[str] = None

    def render(self) -> str:
        parts: List[str] = [self.prompt]
        if self.help_text:
            parts.append(f"({self.help_text})")
        if self.optional:
            parts.append("[press Enter to skip]")
        return " ".join(parts)


def parse_required_text(raw: str) -> str:
    value = raw.strip()
    if not value:
        raise ValueError("Please provide a response.")
    return value


def parse_optional_text(raw: str) -> Optional[str]:
    value = raw.strip()
    return value or None


def parse_float(raw: str) -> Optional[float]:
    value = raw.strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError as exc:  # pragma: no cover - user input guard
        raise ValueError("Enter a numeric value (e.g. 2 or 2.5).") from exc


def parse_multi_value(raw: str) -> List[str]:
    value = raw.strip()
    if not value:
        return []
    entries = [item.strip() for item in re.split(r",|/|;", value)]
    return [entry for entry in entries if entry]


def parse_budget_range(raw: str) -> BudgetRange:
    value = raw.strip()
    if not value:
        return BudgetRange()

    cleaned = value.replace(",", "")
    numbers = re.findall(r"\d+(?:\.\d+)?", cleaned)
    if not numbers:
        raise ValueError(
            "Could not understand that budget. Try formats like '2000-3200' or 'under 2500'."
        )

    floats = [float(num) for num in numbers]
    if len(floats) == 1:
        number = floats[0]
        lowered = cleaned.lower()
        if any(keyword in lowered for keyword in ["under", "below", "max", "up to"]):
            return BudgetRange(maximum=number)
        if any(keyword in lowered for keyword in ["over", "above", "minimum", "at least"]):
            return BudgetRange(minimum=number)
        return BudgetRange(minimum=number, maximum=number)

    minimum, maximum = sorted((floats[0], floats[1]))
    return BudgetRange(minimum=minimum, maximum=maximum)


INTRODUCTION: Sequence[str] = (
    "Let's gather a few details so I can tailor property recommendations for you.",
    "Answer as many questions as you'd like—press Enter to skip anything that's not important.",
)


QUESTIONS: Sequence[PreferenceQuestion] = (
    PreferenceQuestion(
        key="goal",
        prompt="What are you hoping to find today?",
        parser=parse_required_text,
        optional=False,
        help_text="e.g. Family home near good schools",
    ),
    PreferenceQuestion(
        key="city",
        prompt="Which city or region should we focus on?",
        parser=parse_optional_text,
        help_text="You can name multiple cities later if needed",
    ),
    PreferenceQuestion(
        key="neighbourhoods",
        prompt="Any specific neighbourhoods or districts in mind?",
        parser=parse_multi_value,
        help_text="Comma-separated list like Ballard, Fremont",
    ),
    PreferenceQuestion(
        key="property_type",
        prompt="What property type suits you best?",
        parser=parse_optional_text,
        help_text="Apartment, townhouse, single-family, etc.",
    ),
    PreferenceQuestion(
        key="bedrooms",
        prompt="Minimum number of bedrooms?",
        parser=parse_float,
    ),
    PreferenceQuestion(
        key="bathrooms",
        prompt="Minimum number of bathrooms?",
        parser=parse_float,
    ),
    PreferenceQuestion(
        key="outdoor_space",
        prompt="Do you need outdoor space (patio, yard, balcony)?",
        parser=parse_optional_text,
    ),
    PreferenceQuestion(
        key="budget",
        prompt="What's your comfortable monthly budget range?",
        parser=parse_budget_range,
        help_text="Try 2200-2800, 'under 2500', or leave blank",
    ),
    PreferenceQuestion(
        key="must_haves",
        prompt="List any must-have features or amenities:",
        parser=parse_multi_value,
        help_text="e.g. parking, in-unit laundry",
    ),
    PreferenceQuestion(
        key="nice_to_haves",
        prompt="Any nice-to-have features?",
        parser=parse_multi_value,
    ),
    PreferenceQuestion(
        key="commute_priority",
        prompt="How should we think about commute or transit access?",
        parser=parse_optional_text,
    ),
    PreferenceQuestion(
        key="move_in_timing",
        prompt="When are you hoping to move?",
        parser=parse_optional_text,
    ),
    PreferenceQuestion(
        key="notes",
        prompt="Anything else we should keep in mind?",
        parser=parse_optional_text,
    ),
)

