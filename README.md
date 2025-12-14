# Weather & Events Agent Architecture Comparison

Comparison of two approaches to building LLM agents: pre-encoded tool logic (v1) vs. LLM-driven reasoning (v07).

## Problem Statement

Both agents solve the same task: **Find weather and events for a given city and date.**

Both successfully retrieve weather data. The key difference is in **event search strategy**.

## Architecture Differences

### v1: Pre-encoded Strategy ❌

- **Design**: Hardcoded search logic inside `search_events()` tool
- **LLM Role**: Single tool call - delegates all search strategy to the tool
- **Tool Logic**: Tries 4 predefined queries in sequence until one succeeds
- **Visibility**: Tool decisions are hidden from LLM reasoning chain

```python
# v1 has hardcoded fallback queries in search_events():
queries = [
    f"{city} events {date}",
    f"what to do in {city}",
    f"{city} concerts",
    f"{city} nightlife"
]
