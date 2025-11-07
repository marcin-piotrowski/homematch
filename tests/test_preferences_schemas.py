import pytest

from homematch.preferences_schemas import (
    BudgetRange,
    LifestylePreferences,
    PreferenceProfile,
)


def test_budget_range_validation_enforces_bounds():
    with pytest.raises(ValueError):
        BudgetRange(minimum=3000, maximum=2000)


def test_budget_range_describe_and_profile_dict():
    budget = BudgetRange(minimum=2500, maximum=3200)
    assert budget.describe() == "Budget between 2,500 and 3,200"
    assert budget.to_profile_dict() == {"budget_min": 2500, "budget_max": 3200}


def test_lifestyle_preferences_profile_only_includes_set_fields():
    lifestyle = LifestylePreferences(
        must_haves=["balcony", "parking"],
        additional_notes="Prefer quiet streets",
    )
    profile = lifestyle.to_profile_dict()
    assert profile == {
        "must_have_features": ["balcony", "parking"],
        "notes": "Prefer quiet streets",
    }


def test_preference_profile_synthesises_comprehensive_query():
    profile = PreferenceProfile(
        goal="Find a family home.",
        city="Seattle",
        neighbourhoods=["Ballard", "Fremont"],
        property_type="townhouse",
        bedrooms=3,
        bathrooms=2,
        outdoor_space="yard",
        budget=BudgetRange(minimum=3000, maximum=4500),
        lifestyle=LifestylePreferences(
            must_haves=["garden", "office"],
            nice_to_haves=["gym"],
            commute_priority="short commute",
            move_in_timing="ASAP",
            additional_notes="Pets allowed, please.",
        ),
    )

    expected = (
        "Find a family home."
        " in Seattle around Ballard, Fremont."
        " townhouse with at least 3 bedrooms and 2 bathrooms including yard."
        " Budget between 3,000 and 4,500."
        " must include garden, office; ideally offering gym; commute preference: short commute;"
        " target move-in: ASAP."
        " Pets allowed, please."
    )

    assert profile.synthesise_query() == expected.strip()

    profile_dict = profile.to_profile_dict()
    assert profile_dict["city"] == "Seattle"
    assert profile_dict["neighbourhoods"] == ["Ballard", "Fremont"]
    assert profile_dict["budget_min"] == 3000
    assert profile_dict["budget_max"] == 4500
    assert profile_dict["must_have_features"] == ["garden", "office"]
    assert profile_dict["notes"] == "Pets allowed, please."
