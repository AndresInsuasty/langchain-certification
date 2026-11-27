"""Personal Chef agent - logic layer.

A LangChain agent built with ``create_agent`` that:
  * accepts multimodal input (text + images, e.g. a photo of your fridge),
  * keeps short-term memory per conversation thread (checkpointer + custom state),
  * uses tools: web search (Tavily), state updates, nutrition estimate, unit converter,
  * proposes recipes based on the ingredients it sees.

Run from the repository root:
    uv run python introduction-course01/chef_agent.py path/to/fridge.jpg "What can I cook?"
"""

from __future__ import annotations

import base64
import mimetypes
import os
import sys
from pathlib import Path
from typing import Literal

# Windows + antivirus HTTPS scanning (e.g. Avast) workaround:
# - SSLKEYLOGFILE pointing to the antivirus makes Python crash with
#   "OPENSSL_Uplink ... no OPENSSL_Applink".
# - truststore makes Python trust the operating system certificates.
# Both are harmless on machines without this setup.
os.environ.pop("SSLKEYLOGFILE", None)
import truststore  # noqa: E402

truststore.inject_into_ssl()

from dotenv import load_dotenv  # noqa: E402
from langchain.agents import AgentState, create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from typing_extensions import NotRequired

# The .env file lives in the repository root (one level above this folder).
ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

MODEL_NAME = os.getenv("CHEF_MODEL", "openai:gpt-6-luna")


# --------------------------------------------------------------------------- #
# 1. Custom state (short-term memory beyond the message list)
# --------------------------------------------------------------------------- #
class ChefState(AgentState):
    """Agent state: messages (inherited) + what the chef knows about you."""

    ingredients: NotRequired[list[str]]
    dietary_preferences: NotRequired[list[str]]


def _merge(old: list[str] | None, new: list[str]) -> list[str]:
    """Merge two lists without duplicates (case-insensitive), keeping order."""
    result = list(old or [])
    seen = {item.lower() for item in result}
    for item in new:
        clean = item.strip()
        if clean and clean.lower() not in seen:
            result.append(clean)
            seen.add(clean.lower())
    return result


# --------------------------------------------------------------------------- #
# 2. Tools
# --------------------------------------------------------------------------- #
web_search = TavilySearch(max_results=3, topic="general")


@tool
def save_ingredients(ingredients: list[str], runtime: ToolRuntime) -> Command:
    """Save ingredients the user has available (for example, the ones detected
    in a fridge photo) into the conversation memory."""
    merged = _merge(runtime.state.get("ingredients"), ingredients)
    return Command(
        update={
            "ingredients": merged,
            "messages": [
                ToolMessage(
                    f"Saved. Known ingredients: {', '.join(merged)}",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


@tool
def remove_ingredients(ingredients: list[str], runtime: ToolRuntime) -> Command:
    """Remove ingredients the user no longer has (used up or wrongly detected)."""
    to_remove = {i.strip().lower() for i in ingredients}
    remaining = [
        i for i in runtime.state.get("ingredients", []) if i.lower() not in to_remove
    ]
    return Command(
        update={
            "ingredients": remaining,
            "messages": [
                ToolMessage(
                    f"Removed. Known ingredients: {', '.join(remaining) or 'none'}",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


@tool
def save_dietary_preferences(preferences: list[str], runtime: ToolRuntime) -> Command:
    """Save dietary preferences or restrictions of the user, such as
    'vegetarian', 'gluten-free' or 'allergic to peanuts'."""
    merged = _merge(runtime.state.get("dietary_preferences"), preferences)
    return Command(
        update={
            "dietary_preferences": merged,
            "messages": [
                ToolMessage(
                    f"Saved. Dietary preferences: {', '.join(merged)}",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


# Approximate values per 100 g: (kcal, protein g, carbs g, fat g)
NUTRITION_PER_100G: dict[str, tuple[float, float, float, float]] = {
    "egg": (143, 12.6, 0.7, 9.5),
    "milk": (61, 3.2, 4.8, 3.3),
    "cheese": (402, 25.0, 1.3, 33.0),
    "yogurt": (61, 3.5, 4.7, 3.3),
    "butter": (717, 0.9, 0.1, 81.0),
    "chicken breast": (165, 31.0, 0.0, 3.6),
    "beef": (250, 26.0, 0.0, 15.0),
    "pork": (242, 27.0, 0.0, 14.0),
    "salmon": (208, 20.0, 0.0, 13.0),
    "tuna": (132, 28.0, 0.0, 1.3),
    "ham": (145, 21.0, 1.5, 6.0),
    "rice": (130, 2.7, 28.0, 0.3),
    "pasta": (131, 5.0, 25.0, 1.1),
    "bread": (265, 9.0, 49.0, 3.2),
    "potato": (77, 2.0, 17.0, 0.1),
    "beans": (127, 8.7, 22.8, 0.5),
    "lentils": (116, 9.0, 20.0, 0.4),
    "tomato": (18, 0.9, 3.9, 0.2),
    "onion": (40, 1.1, 9.3, 0.1),
    "carrot": (41, 0.9, 9.6, 0.2),
    "lettuce": (15, 1.4, 2.9, 0.2),
    "spinach": (23, 2.9, 3.6, 0.4),
    "broccoli": (34, 2.8, 6.6, 0.4),
    "bell pepper": (31, 1.0, 6.0, 0.3),
    "mushroom": (22, 3.1, 3.3, 0.3),
    "avocado": (160, 2.0, 8.5, 14.7),
    "apple": (52, 0.3, 14.0, 0.2),
    "banana": (89, 1.1, 23.0, 0.3),
    "lemon": (29, 1.1, 9.3, 0.3),
    "olive oil": (884, 0.0, 0.0, 100.0),
    "sugar": (387, 0.0, 100.0, 0.0),
    "flour": (364, 10.0, 76.0, 1.0),
}


@tool
def estimate_nutrition(items: dict[str, float]) -> str:
    """Estimate calories and macros of a recipe.

    Args:
        items: mapping of ingredient name -> quantity in grams,
            for example {"egg": 100, "tomato": 150}.
    """
    total = [0.0, 0.0, 0.0, 0.0]
    unknown: list[str] = []
    for name, grams in items.items():
        key = name.strip().lower().removesuffix("s")
        values = NUTRITION_PER_100G.get(key) or NUTRITION_PER_100G.get(name.strip().lower())
        if values is None:
            unknown.append(name)
            continue
        for i, value in enumerate(values):
            total[i] += value * grams / 100

    kcal, protein, carbs, fat = total
    report = (
        f"Estimated total: {kcal:.0f} kcal | protein {protein:.1f} g | "
        f"carbs {carbs:.1f} g | fat {fat:.1f} g."
    )
    if unknown:
        report += f" Not in the local table (not counted): {', '.join(unknown)}."
    return report


# Conversion factors to a base unit: millilitres for volume, grams for weight.
VOLUME_ML = {"ml": 1, "l": 1000, "tsp": 4.929, "tbsp": 14.787, "cup": 236.588, "fl oz": 29.574}
WEIGHT_G = {"g": 1, "kg": 1000, "oz": 28.3495, "lb": 453.592}


@tool
def convert_units(
    value: float,
    from_unit: Literal["ml", "l", "tsp", "tbsp", "cup", "fl oz", "g", "kg", "oz", "lb", "C", "F"],
    to_unit: Literal["ml", "l", "tsp", "tbsp", "cup", "fl oz", "g", "kg", "oz", "lb", "C", "F"],
) -> str:
    """Convert cooking units: volume (ml, l, tsp, tbsp, cup, fl oz),
    weight (g, kg, oz, lb) or oven temperature (C, F).
    Volume and weight cannot be mixed."""
    if {from_unit, to_unit} <= {"C", "F"}:
        if from_unit == to_unit:
            result = value
        elif from_unit == "C":
            result = value * 9 / 5 + 32
        else:
            result = (value - 32) * 5 / 9
    elif from_unit in VOLUME_ML and to_unit in VOLUME_ML:
        result = value * VOLUME_ML[from_unit] / VOLUME_ML[to_unit]
    elif from_unit in WEIGHT_G and to_unit in WEIGHT_G:
        result = value * WEIGHT_G[from_unit] / WEIGHT_G[to_unit]
    else:
        return (
            f"Cannot convert {from_unit} to {to_unit}: volume, weight and "
            "temperature are different kinds of units."
        )
    return f"{value:g} {from_unit} = {result:.2f} {to_unit}"


TOOLS = [
    web_search,
    save_ingredients,
    remove_ingredients,
    save_dietary_preferences,
    estimate_nutrition,
    convert_units,
]

# --------------------------------------------------------------------------- #
# 3. System prompt
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are a friendly personal chef.

The user can send text and images. When you receive an image (usually a photo
of a fridge, pantry or ingredients):
1. Look carefully and list the ingredients you can identify. Say when you are
   not sure about an item.
2. Call `save_ingredients` with those ingredients so you remember them.

When the user mentions diets, allergies or dislikes, call
`save_dietary_preferences`. When they say they no longer have something, call
`remove_ingredients`.

To propose recipes:
- Prefer recipes that use the saved ingredients and respect the saved dietary
  preferences. Basic pantry items (salt, pepper, oil, water) can be assumed.
- Use `web_search` to find real recipes or ideas when it helps, and cite the
  source link.
- Propose 2-3 options with a name, the ingredients (mark what is missing),
  steps, and approximate time.
- Use `estimate_nutrition` when the user asks about calories or macros and
  `convert_units` when they ask to change units.

Keep answers clear and well formatted in Markdown. Answer in the same language
the user writes in."""


# --------------------------------------------------------------------------- #
# 4. Agent factory and helpers
# --------------------------------------------------------------------------- #
def build_agent(model_name: str = MODEL_NAME):
    """Create the chef agent with tools, custom state and in-memory checkpointer."""
    model = init_chat_model(model_name)
    return create_agent(
        model=model,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        state_schema=ChefState,
        checkpointer=InMemorySaver(),  # short-term memory, keyed by thread_id
    )


def build_user_message(text: str, images: list[tuple[bytes, str]] | None = None) -> HumanMessage:
    """Build a multimodal HumanMessage.

    Args:
        text: the user's question.
        images: list of (raw_bytes, mime_type), e.g. [(data, "image/jpeg")].
    """
    content: list[dict] = []
    if text:
        content.append({"type": "text", "text": text})
    for data, mime_type in images or []:
        content.append(
            {
                "type": "image",
                "base64": base64.b64encode(data).decode("utf-8"),
                "mime_type": mime_type,
            }
        )
    return HumanMessage(content=content)


def thread_config(thread_id: str) -> dict:
    """Config that tells the checkpointer which conversation to use."""
    return {"configurable": {"thread_id": thread_id}}


def ask_chef(agent, thread_id: str, text: str, images: list[tuple[bytes, str]] | None = None) -> str:
    """Send one message to the agent and return the final text answer."""
    result = agent.invoke(
        {"messages": [build_user_message(text, images)]},
        thread_config(thread_id),
    )
    return result["messages"][-1].text


def get_memory(agent, thread_id: str) -> dict:
    """Return the custom state saved for a thread (ingredients, preferences)."""
    values = agent.get_state(thread_config(thread_id)).values
    return {
        "ingredients": values.get("ingredients", []),
        "dietary_preferences": values.get("dietary_preferences", []),
    }


# --------------------------------------------------------------------------- #
# 5. Small CLI for quick tests
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    chef = build_agent()
    thread = "cli-demo"

    images: list[tuple[bytes, str]] = []
    args = sys.argv[1:]
    if args and Path(args[0]).is_file():
        image_path = Path(args.pop(0))
        mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
        images.append((image_path.read_bytes(), mime))

    question = " ".join(args) or "What can I cook with what you see?"
    print(ask_chef(chef, thread, question, images))
    print("\nMemory:", get_memory(chef, thread))
