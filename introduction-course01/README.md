# Course 01 – Introduction to LangChain: Personal Chef 🍳

A personal chef agent built with LangChain's `create_agent`.
Send it a **photo of your fridge** (or any ingredients) and it proposes recipes
with the ingredients it sees.

## Concepts practiced

| Concept | Where |
|---|---|
| `create_agent` from `langchain.agents` | `build_agent()` in [`chef_agent.py`](chef_agent.py) |
| **Multimodal input** (text + images) | `build_user_message()` sends standard `image` content blocks (base64) |
| **Tools** | Tavily web search, `save_ingredients`, `remove_ingredients`, `save_dietary_preferences`, `estimate_nutrition`, `convert_units` |
| **Short-term memory** | `InMemorySaver` checkpointer + `thread_id` for each conversation |
| **Custom state** | `ChefState(AgentState)` with `ingredients` and `dietary_preferences`, updated by tools through `ToolRuntime` + `Command` |
| Separate logic and UI | `chef_agent.py` (logic) and `app.py` (Streamlit) |

## How it works

```
 user text + photo ──► HumanMessage(content=[text, image])
                              │
                              ▼
                   create_agent (gpt-6-luna)
            ┌─────────────────┼──────────────────┐
            ▼                 ▼                  ▼
   save_ingredients      web_search        estimate_nutrition
   save_dietary_pref.    (Tavily)          convert_units
            │
            ▼
   ChefState  ◄── InMemorySaver (memory per thread_id)
```

1. The model looks at the image and lists the ingredients.
2. It calls `save_ingredients`, which writes them into the agent state.
3. It searches the web for real recipes and proposes 2–3 options.
4. In later messages it still remembers your ingredients and diet,
   because the checkpointer stores the state for each `thread_id`.

## Run it

From the **repository root**:

```bash
uv sync                                         # install dependencies
cp .env.example .env                            # then add your API keys

# Streamlit interface
uv run streamlit run introduction-course01/app.py

# or a quick test in the terminal
uv run python introduction-course01/chef_agent.py path/to/fridge.jpg "What can I cook?"
```

Required keys in `.env`: `OPENAI_API_KEY`, `TAVILY_API_KEY`.
Optional: `CHEF_MODEL` to use another model (default `openai:gpt-6-luna`);
it must accept images.

## Notes

- The memory is **in RAM**: it is lost when the app stops. That is enough for
  short-term memory. Long-term memory would need a persistent store.
- The nutrition values come from a small local table and are only estimates.
