"""Pydantic models describing the interactive preference gathering flow."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field, validator


class BudgetRange(BaseModel):
    """Structured representation of a renter's or buyer's budget."""

    minimum: Optional[float] = Field(
        default=None,
        ge=0,
        description="Lower bound of the user's budget (inclusive).",
    )
    maximum: Optional[float] = Field(
        default=None,
        ge=0,
        description="Upper bound of the user's budget (inclusive).",
    )

    @validator("maximum")
    def _ensure_bounds(cls, maximum: Optional[float], values: Dict[str, Optional[float]]):
        minimum = values.get("minimum")
        if maximum is not None and minimum is not None and maximum < minimum:
            raise ValueError("maximum must be greater than or equal to minimum")
        return maximum

    def describe(self) -> str:
        if self.minimum is None and self.maximum is None:
            return "No budget limits provided."
        if self.minimum is None:
            return f"Budget up to {self.maximum:,.0f}"
        if self.maximum is None:
            return f"Budget from {self.minimum:,.0f} and above"
        if self.minimum == self.maximum:
            return f"Budget around {self.minimum:,.0f}"
        return f"Budget between {self.minimum:,.0f} and {self.maximum:,.0f}"

    def to_profile_dict(self) -> Dict[str, float]:
        data: Dict[str, float] = {}
        if self.minimum is not None:
            data["budget_min"] = self.minimum
        if self.maximum is not None:
            data["budget_max"] = self.maximum
        return data


class LifestylePreferences(BaseModel):
    """Less tangible lifestyle preferences gathered during the interview."""

    must_haves: List[str] = Field(default_factory=list, description="Non-negotiable amenities")
    nice_to_haves: List[str] = Field(
        default_factory=list, description="Preferred but optional amenities"
    )
    commute_priority: Optional[str] = Field(
        default=None, description="How the user thinks about their commute"
    )
    move_in_timing: Optional[str] = Field(
        default=None, description="Timing or urgency for a move"
    )
    additional_notes: Optional[str] = Field(
        default=None, description="Free-form details that do not fit other slots"
    )

    def to_profile_dict(self) -> Dict[str, object]:
        profile: Dict[str, object] = {}
        if self.must_haves:
            profile["must_have_features"] = self.must_haves
        if self.nice_to_haves:
            profile["nice_to_have_features"] = self.nice_to_haves
        if self.commute_priority:
            profile["commute_priority"] = self.commute_priority
        if self.move_in_timing:
            profile["move_in_timing"] = self.move_in_timing
        if self.additional_notes:
            profile["notes"] = self.additional_notes
        return profile


class PreferenceProfile(BaseModel):
    """Validated preference bundle captured from the interactive CLI."""

    goal: str = Field(
        description="Headline goal articulated by the user (e.g. find a family home)",
    )
    city: Optional[str] = Field(default=None, description="Primary city or region")
    neighbourhoods: List[str] = Field(
        default_factory=list, description="Target neighbourhoods or districts"
    )
    property_type: Optional[str] = Field(
        default=None, description="Property type such as apartment, townhouse, etc."
    )
    bedrooms: Optional[float] = Field(
        default=None, ge=0, description="Minimum number of bedrooms required"
    )
    bathrooms: Optional[float] = Field(
        default=None, ge=0, description="Minimum number of bathrooms required"
    )
    outdoor_space: Optional[str] = Field(
        default=None, description="Desired outdoor space preferences"
    )
    budget: BudgetRange = Field(default_factory=BudgetRange)
    lifestyle: LifestylePreferences = Field(default_factory=LifestylePreferences)

    def to_profile_dict(self) -> Dict[str, object]:
        """Return a flattened dictionary suitable for RAG profile metadata."""

        profile: Dict[str, object] = {
            key: value
            for key, value in {
                "city": self.city,
                "neighbourhoods": self.neighbourhoods or None,
                "property_type": self.property_type,
                "bedrooms": self.bedrooms,
                "bathrooms": self.bathrooms,
                "outdoor_space": self.outdoor_space,
            }.items()
            if value
        }
        profile.update(self.budget.to_profile_dict())
        profile.update(self.lifestyle.to_profile_dict())
        return profile

    def synthesise_query(self) -> str:
        """Create a natural-language query from the structured preferences."""

        segments: List[str] = []
        goal = self.goal.strip()
        if goal:
            segments.append(goal.rstrip("."))

        location_fragments: List[str] = []
        if self.city:
            location_fragments.append(f"in {self.city}")
        if self.neighbourhoods:
            neighbourhoods = ", ".join(self.neighbourhoods)
            location_fragments.append(f"around {neighbourhoods}")
        if location_fragments:
            segments.append(" ".join(location_fragments))

        property_fragments: List[str] = []
        if self.property_type:
            property_fragments.append(self.property_type)
        if self.bedrooms:
            property_fragments.append(f"with at least {self.bedrooms:g} bedrooms")
        if self.bathrooms:
            property_fragments.append(f"and {self.bathrooms:g} bathrooms")
        if self.outdoor_space:
            property_fragments.append(f"including {self.outdoor_space}")
        if property_fragments:
            segments.append(" ".join(property_fragments))

        budget_text = self.budget.describe()
        if budget_text and "No budget" not in budget_text:
            segments.append(budget_text)

        lifestyle_bits: List[str] = []
        if self.lifestyle.must_haves:
            lifestyle_bits.append(
                "must include " + ", ".join(self.lifestyle.must_haves)
            )
        if self.lifestyle.nice_to_haves:
            lifestyle_bits.append(
                "ideally offering " + ", ".join(self.lifestyle.nice_to_haves)
            )
        if self.lifestyle.commute_priority:
            lifestyle_bits.append(
                f"commute preference: {self.lifestyle.commute_priority}"
            )
        if self.lifestyle.move_in_timing:
            lifestyle_bits.append(
                f"target move-in: {self.lifestyle.move_in_timing}"
            )
        if lifestyle_bits:
            segments.append("; ".join(lifestyle_bits))

        if self.lifestyle.additional_notes:
            segments.append(self.lifestyle.additional_notes)

        sentence = ". ".join(segment.strip() for segment in segments if segment.strip())
        return sentence.strip() if sentence else "Find suitable property listings."

