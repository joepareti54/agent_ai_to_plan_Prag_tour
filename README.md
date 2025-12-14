# Weather & Events Agent Architecture Comparison

Comparison of two approaches to building LLM agents: pre-encoded tool logic (v1) vs. LLM-driven reasoning (v07).

## Problem Statement

Both agents solve the same task: **Find weather and events for a given city and date.**

Both successfully retrieve weather data. The key difference is in **event search strategy**.

## Architecture Differences

### v1: Pre-encoded Strategy ❌

- **Design**: Hardcoded search logic inside search_events() tool
- **LLM Role**: Single tool call - delegates all search strategy to the tool
- **Tool Logic**: Tries 4 predefined queries in sequence until one succeeds
- **Visibility**: Tool decisions are hidden from LLM reasoning chain

### v07: LLM-driven Reasoning ✓

- **Design**: LLM decides search strategy dynamically
- **LLM Role**: Active reasoning - interprets task and selects appropriate tool calls
- **Tool Logic**: Simple, single-purpose functions (no hardcoded fallbacks)
- **Visibility**: Full reasoning chain visible in LLM's thought process

## Key Insights

| Aspect | v1 (Pre-encoded) | v07 (LLM-driven) |
|--------|------------------|------------------|
| **Decision Making** | Tool controls logic | LLM controls logic |
| **Flexibility** | Rigid, predefined paths | Adaptive, contextual |
| **Debugging** | Hidden in tool code | Visible in reasoning |
| **Maintenance** | Update tool code | Update prompts/tools |

## Usage

```bash
export ANTHROPIC_API_KEY="your-key-here"
python v1.py  # Pre-encoded strategy
python v07.py # LLM-driven strategy
