#!/usr/bin/env python
# coding: utf-8

# # A hands-on guide to LLM-based AI Agents
# # Solutions to Exercise Block 2 - Version 07
# #### ML Prague 2025
# #### Philipp Wendland <pwendland@deloitte.de>

from smolagents import CodeAgent, LiteLLMModel, ToolCallingAgent
import os
from dotenv import load_dotenv
print("=== LOADING ENVIRONMENT VARIABLES ===")
load_dotenv()

# ============================================================================
# TOOLS WITH IMPROVED ERROR HANDLING
# ============================================================================

import requests
import time
from smolagents import tool

@tool
def get_weather(latitude: float, longitude: float) -> dict:
    """
    Obtains the current weather based on a given location
    Args:
        latitude: float of latitude of the given location
        longitude: float of longitude of the given location
    Returns:
        dict containing
            "current_temp": current temperature in celsius
            "cloud_cover": current cloud cover in percent
            "precipitation": current precipitation in mm
    """
    try:
        response = requests.get(
            f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}"
            f"&current=temperature_2m,cloud_cover,precipitation&hourly=temperature_2m,precipitation_probability,cloud_cover",
            timeout=10
        )
        response.raise_for_status()
        response_data = response.json()
        return {
            "current_temp": response_data['current']['temperature_2m'],
            "cloud_cover": response_data['current']['cloud_cover'],
            "precipitation": response_data['current']['precipitation']
        }
    except Exception as e:
        return {"error": f"Weather data not available: {str(e)}"}


# ============================================================================
# WEB SEARCH WITH MULTI-BACKEND ROTATION (Infrastructure resilience only)
# ============================================================================

@tool
def web_search(query: str, max_results: int = 5) -> str:
    """
    Searches the web using DuckDuckGo with automatic backend rotation.
    The LLM controls what to search; this tool handles how to search reliably.
    
    Args:
        query: The search query string
        max_results: Maximum number of results to return (default 5)
    
    Returns:
        Formatted search results with titles, URLs, and snippets, or an error message
    """
    from duckduckgo_search import DDGS
    
    # Try different backends in order
    strategies = [
        {"backend": "api", "delay": 0},
        {"backend": "html", "delay": 2},
        {"backend": "lite", "delay": 3},
    ]
    
    for strategy in strategies:
        try:
            time.sleep(strategy["delay"])
            
            with DDGS() as ddgs:
                results = list(ddgs.text(
                    query, 
                    max_results=max_results,
                    backend=strategy["backend"]
                ))
            
            if not results:
                continue
                
            # Format results
            formatted = f"Search results for '{query}':\n\n"
            for i, result in enumerate(results, 1):
                formatted += f"{i}. {result.get('title', 'No title')}\n"
                formatted += f"   URL: {result.get('href', 'No URL')}\n"
                formatted += f"   {result.get('body', 'No description')}\n\n"
            
            return formatted
            
        except Exception as e:
            error_msg = str(e)
            if "ratelimit" in error_msg.lower() or "202" in error_msg:
                continue  # Try next strategy
            else:
                return f"Search error: {error_msg}"
    
    # All strategies failed
    return (
        f"Unable to search for '{query}' due to rate limiting. "
        "The search service is temporarily unavailable."
    )


# ============================================================================
# WEBPAGE VISITOR WITH CONTENT TRUNCATION
# ============================================================================

import re
from markdownify import markdownify
from requests.exceptions import RequestException

@tool
def visit_webpage(url: str) -> str:
    """
    Visits a webpage at the given URL and returns its content as a markdown string.
    
    Args:
        url: The URL of the webpage to visit.
    
    Returns:
        The content of the webpage converted to Markdown, or an error message if the request fails.
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        
        # Convert the HTML content to Markdown
        markdown_content = markdownify(response.text).strip()
        
        # Remove multiple line breaks
        markdown_content = re.sub(r"\n{3,}", "\n\n", markdown_content)
        
        # Limit content length to avoid token issues
        max_length = 8000
        if len(markdown_content) > max_length:
            markdown_content = markdown_content[:max_length] + "\n\n[Content truncated...]"
        
        return markdown_content
        
    except RequestException as e:
        return f"Error fetching the webpage: {str(e)}"
    except Exception as e:
        return f"An unexpected error occurred: {str(e)}"


# ============================================================================
# MULTI-AGENT SYSTEM - LLM CONTROLS ALL DECISIONS
# ============================================================================

import random

def retry_with_exponential_backoff(func, *args, retries=3, base_delay=1, **kwargs):
    """Retry function with exponential backoff for transient errors"""
    for attempt in range(retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            error_msg = str(e).lower()
            
            if "rate" in error_msg or "limit" in error_msg or "429" in error_msg:
                if attempt < retries - 1:
                    wait_time = (base_delay * (2 ** attempt)) + random.uniform(0, 1)
                    print(f"⚠️  Rate limit detected. Waiting {wait_time:.1f}s before retry {attempt + 1}/{retries}...")
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(f"Failed after {retries} retries due to rate limits")
            else:
                raise  # Re-raise non-rate-limit errors immediately
    
    raise RuntimeError(f"Failed after {retries} retries")


# ============================================================================
# INITIALIZE AGENTS
# ============================================================================

# Model
model = LiteLLMModel(
    model_id="claude-3-7-sonnet-20250219",
    api_key=os.getenv("ANTHROPIC_API_KEY"),
    max_tokens=800
)

# Weather agent - specialized for weather only
weather_agent = ToolCallingAgent(
    tools=[get_weather],
    model=model,
    name="weather_agent",
    description="Retrieves current weather data for any location given coordinates.",
    max_steps=2
)

# Web agent - can search and visit pages, LLM decides what/when/how
web_agent = ToolCallingAgent(
    tools=[web_search, visit_webpage],  # NO search_events - let LLM reason
    model=model,
    max_steps=4,
    name="web_agent",
    description="Searches the web and can visit specific webpages. LLM decides search queries and which pages to visit.",
)

# Manager agent - coordinates the specialized agents
manager_agent = CodeAgent(
    tools=[],
    model=model,
    managed_agents=[web_agent, weather_agent],
    additional_authorized_imports=["datetime", "time"],
    max_steps=6
)


# ============================================================================
# PROMPT - LET LLM DECIDE THE STRATEGY
# ============================================================================

prompt = """
Please help me plan an evening in Prague:

1. First, get the current weather in Prague (coordinates: 50.0755, 14.4378)
2. Then, find events happening in Prague this evening

For the events search:
- Decide what search queries would be most effective
- If you encounter rate limits, try different search terms
- You can visit specific webpages if you find relevant event listing URLs
- Focus on finding actual event listings with venues and times

Provide a summary with:
- Current weather conditions
- Specific events you found (with times/venues if available)
- Recommendations based on the weather
"""


# ============================================================================
# EXECUTE
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("🤖 Starting Multi-Agent Prague Evening Planner v07")
    print("=" * 80)
    
    try:
        result = retry_with_exponential_backoff(
            manager_agent.run, 
            prompt,
            retries=2,
            base_delay=2
        )
        
        print("\n" + "=" * 80)
        print("✅ FINAL RESULT")
        print("=" * 80)
        print(result)
        
    except Exception as e:
        print("\n" + "=" * 80)
        print("❌ ERROR")
        print("=" * 80)
        print(f"The agent system encountered an error: {str(e)}")
