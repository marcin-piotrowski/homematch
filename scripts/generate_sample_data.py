"""LLM-powered data generator for synthetic real-estate listings."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import openai


DEFAULT_COUNT = 50
DEFAULT_OUTPUT = Path("data/samples/listings.json")
MAX_LISTINGS_PER_CALL = 50
MINIMUM_FIELDS = {"id", "title", "description", "location", "price", "bedrooms"}


def _load_env_settings() -> Dict[str, Any]:
    """Return OpenAI configuration derived from environment variables."""

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY must be set to generate synthetic listing data."
        )

    openai.api_key = api_key
    api_base = os.getenv("OPENAI_API_BASE")
    if api_base:
        openai.api_base = api_base

    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    max_tokens_env = os.getenv("MAX_TOKENS")
    max_tokens = int(max_tokens_env) if max_tokens_env else None

    return {"model": model, "temperature": temperature, "max_tokens": max_tokens}


def _build_prompt(batch_size: int) -> Sequence[Dict[str, str]]:
    """Construct chat messages requesting ``batch_size`` listings."""

    system_message = {
        "role": "system",
        "content": [
            {"type": "text", "text": "You are a careful data generator that only outputs strict JSON arrays."}
        ],
    }

    user_message_text = (
        "Generate exactly {n} unique and diverse residential real-estate listings as "
        "a single JSON array. Each entry must be an object with these required keys: "
        "id, title, description, location, price, bedrooms. Optional keys you may "
        "include: neighborhood, bathrooms, house_size, neighborhood_description, "
        "square_feet, amenities, url. Values must be realistic but fictional. "
        "Descriptions should be 2-4 sentences. Keep pricing and bedroom counts "
        "varied. Return ONLY valid JSON. No prose, markdown, or comments.\n\n"
        "Match this tone and richness when writing descriptions (do NOT repeat it "
        "verbatim; it is just an example of style):\n"
        "Neighborhood: Green Oaks\n"
        "Price: $800,000\n"
        "Bedrooms: 3\n"
        "Bathrooms: 2\n"
        "House Size: 2,000 sqft\n"
        "Description: Welcome to this eco-friendly oasis nestled in the heart of "
        "Green Oaks. This charming 3-bedroom, 2-bathroom home boasts energy-"
        "efficient features such as solar panels and a well-insulated structure. "
        "Natural light floods the living spaces, highlighting the beautiful "
        "hardwood floors and eco-conscious finishes. The open-concept kitchen and "
        "dining area lead to a spacious backyard with a vegetable garden, perfect "
        "for the eco-conscious family. Embrace sustainable living without "
        "compromising on style in this Green Oaks gem.\n"
        "Neighborhood Description: Green Oaks is a close-knit, environmentally-"
        "conscious community with access to organic grocery stores, community "
        "gardens, and bike paths. Take a stroll through the nearby Green Oaks Park "
        "or grab a cup of coffee at the cozy Green Bean Cafe. With easy access to "
        "public transportation and bike lanes, commuting is a breeze.\n\n"
        "Output requirements: return only a JSON array with {n} objects."
    ).format(n=batch_size)

    user_message = {
        "role": "user",
        "content": [{"type": "text", "text": user_message_text}],
    }

    return [system_message, user_message]


def _call_openai(messages: Sequence[Dict[str, str]], *, config: Dict[str, Any]) -> str:
    """Call the OpenAI ChatCompletion API with retries."""

    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            response = openai.ChatCompletion.create(  # type: ignore[attr-defined]
                messages=messages,
                model=config["model"],
                temperature=config["temperature"],
                max_tokens=config.get("max_tokens"),
            )
        except Exception as exc:  # pragma: no cover - network failure paths
            if attempt == max_retries:
                raise
            sleep_for = 2**attempt
            time.sleep(sleep_for)
            continue

        choice = response["choices"][0]
        return choice["message"]["content"]

    raise RuntimeError("OpenAI API call failed after retries")


def _parse_json_array(payload: str) -> List[Dict[str, Any]]:
    """Parse ``payload`` as JSON and ensure it is an array of dicts."""

    data = json.loads(payload)
    if not isinstance(data, list):
        raise ValueError("Model response was not a JSON array")

    listings: List[Dict[str, Any]] = []
    for entry in data:
        if isinstance(entry, dict):
            listings.append(dict(entry))
    return listings


def _sanitize_number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        multiplier = 1.0
        if cleaned.endswith("m"):
            multiplier = 1_000_000.0
            cleaned = cleaned[:-1]
        elif cleaned.endswith("k"):
            multiplier = 1_000.0
            cleaned = cleaned[:-1]
        digits = re.sub(r"[^0-9.]+", "", cleaned)
        if digits:
            try:
                return float(digits) * multiplier
            except ValueError:
                return None
    return None


def _coerce_bedrooms(value: Any, context: Iterable[str]) -> int:
    numeric = _sanitize_number(value)
    if numeric is not None and numeric > 0:
        return int(round(numeric))

    pattern = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*bed", re.IGNORECASE)
    for text in context:
        if not text:
            continue
        match = pattern.search(text)
        if match:
            try:
                return int(round(float(match.group(1))))
            except ValueError:
                continue
    return 2


def _ensure_title(data: Dict[str, Any], *, bedrooms: int) -> str:
    title = data.get("title")
    if isinstance(title, str) and title.strip():
        return title.strip()

    location = data.get("location") or data.get("neighborhood")
    if isinstance(location, str) and location.strip():
        return f"{bedrooms}-bedroom home in {location.strip()}"
    return f"{bedrooms}-bedroom listing"


def _ensure_location(data: Dict[str, Any]) -> str:
    location = data.get("location")
    if isinstance(location, str) and location.strip():
        return location.strip()
    for key in ("neighborhood", "city"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "Unknown"


def _normalise_entry(
    data: Dict[str, Any],
    *,
    sequential_id: str,
    existing_ids: set[str],
) -> Dict[str, Any]:
    entry = dict(data)

    candidate_id = str(entry.get("id") or "").strip()
    if not candidate_id or candidate_id in existing_ids:
        candidate_id = sequential_id
    existing_ids.add(candidate_id)
    entry["id"] = candidate_id

    price_value = _sanitize_number(entry.get("price"))
    if price_value is not None:
        entry["price"] = int(price_value) if price_value.is_integer() else price_value

    bedrooms = _coerce_bedrooms(
        entry.get("bedrooms"),
        context=(
            entry.get("title", ""),
            entry.get("description", ""),
        ),
    )
    entry["bedrooms"] = bedrooms

    description = entry.get("description")
    if not isinstance(description, str) or not description.strip():
        entry["description"] = "No description provided."
    else:
        entry["description"] = description.strip()

    entry["location"] = _ensure_location(entry)
    entry["title"] = _ensure_title(entry, bedrooms=bedrooms)

    bathrooms = _sanitize_number(entry.get("bathrooms"))
    if bathrooms is not None:
        entry["bathrooms"] = (
            int(bathrooms) if bathrooms.is_integer() else bathrooms
        )

    # Normalise house_size into square_feet when possible.
    house_size = entry.get("house_size")
    square_feet = entry.get("square_feet")
    size_value = square_feet if square_feet is not None else house_size
    parsed_size = _sanitize_number(size_value)
    if parsed_size is not None:
        entry["square_feet"] = (
            int(parsed_size) if parsed_size.is_integer() else parsed_size
        )

    return entry


def _normalise_listings(raw_listings: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalised: List[Dict[str, Any]] = []
    existing_ids: set[str] = set()

    for index, record in enumerate(raw_listings, start=1):
        sequential_id = f"list-{index:04d}"
        normalised.append(
            _normalise_entry(record, sequential_id=sequential_id, existing_ids=existing_ids)
        )

    for entry in normalised:
        for required_key in MINIMUM_FIELDS:
            if required_key not in entry:
                entry[required_key] = "" if required_key != "bedrooms" else 2

    return normalised


def generate_samples(count: int = DEFAULT_COUNT, output_path: Path | str = DEFAULT_OUTPUT) -> Path:
    """Generate ``count`` synthetic listings and write them to ``output_path``."""

    if count <= 0:
        raise ValueError("count must be a positive integer")

    config = _load_env_settings()
    remaining = count
    batches: List[Dict[str, Any]] = []

    while remaining > 0:
        batch_size = min(MAX_LISTINGS_PER_CALL, remaining)
        messages = _build_prompt(batch_size)
        try:
            payload = _call_openai(messages, config=config)
            batch = _parse_json_array(payload)
        except Exception:
            # Retry once with an explicit reminder for strict JSON.
            reminder_messages = list(messages)
            reminder_messages.append(
                {
                    "role": "system",
                    "content": "Reminder: respond with ONLY a JSON array of objects.",
                }
            )
            payload = _call_openai(reminder_messages, config=config)
            batch = _parse_json_array(payload)

        if len(batch) != batch_size:
            batch = batch[:batch_size]
            if len(batch) < batch_size:
                # Pad with empty dicts to trigger deterministic fallbacks.
                batch.extend({} for _ in range(batch_size - len(batch)))

        batches.extend(batch)
        remaining -= batch_size

    listings = _normalise_listings(batches[:count])

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(listings, handle, ensure_ascii=False, indent=2)

    first_keys = sorted(listings[0].keys()) if listings else []
    print(
        f"Generated {len(listings)} listings -> {output} (first record keys: {first_keys})"
    )
    return output


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic real-estate listings using an LLM",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=DEFAULT_COUNT,
        help="Number of listings to generate (default: %(default)s)",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUTPUT),
        help="Output JSON path (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - CLI glue
    args = _parse_args(argv)
    generate_samples(count=args.n, output_path=args.out)


if __name__ == "__main__":  # pragma: no cover - script usage
    main()
