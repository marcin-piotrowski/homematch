"""Utilities for running the conversational preference gathering workflow."""

from __future__ import annotations

from typing import Callable, Dict, List

from .preferences_schemas import BudgetRange, LifestylePreferences, PreferenceProfile
from .questions import INTRODUCTION, QUESTIONS, PreferenceQuestion


InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


def _prompt_user(question: PreferenceQuestion, input_fn: InputFn, output_fn: OutputFn):
    """Display *question* and return the parsed answer."""

    while True:
        output_fn("")
        output_fn(question.render())
        raw = input_fn("> ")
        if question.optional and not raw.strip():
            return None
        try:
            parsed = question.parser(raw)
        except ValueError as exc:
            output_fn(f"  ⚠️  {exc}")
            continue
        return parsed


def gather_preferences(input_fn: InputFn = input, output_fn: OutputFn = print) -> PreferenceProfile:
    """Run the interactive interview and return a validated preference profile."""

    for line in INTRODUCTION:
        output_fn(line)

    answers: Dict[str, object] = {}
    for question in QUESTIONS:
        response = _prompt_user(question, input_fn, output_fn)
        if response in (None, ""):
            continue
        if isinstance(response, list) and not response:
            continue
        answers[question.key] = response

    lifestyle = LifestylePreferences(
        must_haves=answers.get("must_haves", []) or [],
        nice_to_haves=answers.get("nice_to_haves", []) or [],
        commute_priority=answers.get("commute_priority"),
        move_in_timing=answers.get("move_in_timing"),
        additional_notes=answers.get("notes"),
    )

    profile = PreferenceProfile(
        goal=answers.get("goal", "Find suitable property listings."),
        city=answers.get("city"),
        neighbourhoods=answers.get("neighbourhoods", []) or [],
        property_type=answers.get("property_type"),
        bedrooms=answers.get("bedrooms"),
        bathrooms=answers.get("bathrooms"),
        outdoor_space=answers.get("outdoor_space"),
        budget=answers.get("budget", BudgetRange()),
        lifestyle=lifestyle,
    )
    return profile


def summarise_preferences(profile: PreferenceProfile) -> List[str]:
    """Return human-readable summary lines of *profile* for CLI output."""

    summary: List[str] = ["--- Preference Summary ---"]
    summary.append(f"Goal: {profile.goal}")
    if profile.city:
        summary.append(f"Focus area: {profile.city}")
    if profile.neighbourhoods:
        summary.append("Neighbourhoods: " + ", ".join(profile.neighbourhoods))
    if profile.property_type:
        summary.append(f"Property type: {profile.property_type}")
    if profile.bedrooms:
        summary.append(f"Bedrooms: {profile.bedrooms:g}+")
    if profile.bathrooms:
        summary.append(f"Bathrooms: {profile.bathrooms:g}+")
    if profile.outdoor_space:
        summary.append(f"Outdoor space: {profile.outdoor_space}")

    budget_profile = profile.budget.describe()
    if budget_profile and "No budget" not in budget_profile:
        summary.append(budget_profile)

    if profile.lifestyle.must_haves:
        summary.append("Must-haves: " + ", ".join(profile.lifestyle.must_haves))
    if profile.lifestyle.nice_to_haves:
        summary.append("Nice-to-haves: " + ", ".join(profile.lifestyle.nice_to_haves))
    if profile.lifestyle.commute_priority:
        summary.append(f"Commute: {profile.lifestyle.commute_priority}")
    if profile.lifestyle.move_in_timing:
        summary.append(f"Move-in timing: {profile.lifestyle.move_in_timing}")
    if profile.lifestyle.additional_notes:
        summary.append(f"Notes: {profile.lifestyle.additional_notes}")

    return summary


def render_query_and_profile(profile: PreferenceProfile) -> Dict[str, object]:
    """Return a dict containing the synthesised query and profile metadata."""

    return {
        "query": profile.synthesise_query(),
        "profile": profile.to_profile_dict() or None,
    }


def run_interactive_session(
    input_fn: InputFn = input, output_fn: OutputFn = print
) -> Dict[str, object]:
    """Convenience helper used by the CLI command."""

    profile = gather_preferences(input_fn=input_fn, output_fn=output_fn)
    summary_lines = summarise_preferences(profile)
    for line in summary_lines:
        output_fn(line)

    output_fn("")
    output_fn("Generating recommendations...")
    return render_query_and_profile(profile)

