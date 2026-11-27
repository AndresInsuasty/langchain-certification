# LangChain Certification – Study Projects

My hands-on projects while studying for the LangChain certification
(LangChain Academy courses). Each course has its own folder.

| Folder | Course | Project |
|---|---|---|
| [`introduction-course01`](introduction-course01) | Introduction to LangChain | Multimodal personal chef agent (fridge photo → recipes) with tools, short-term memory and a Streamlit UI |

## Setup

This repository is one [uv](https://docs.astral.sh/uv/) project shared by all courses.

```bash
uv sync
cp .env.example .env   # add your own API keys; .env is ignored by git
```

Then follow the README inside each course folder.

## Stack

- Python 3.12, uv
- LangChain 1.x (`create_agent`), LangGraph
- OpenAI models, Tavily search
- Streamlit
