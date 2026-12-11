

import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

from agent.tools import (
    get_overall_performance,
    get_process_bottlenecks,
    get_pod_bottlenecks,
    get_hourly_bottlenecks,
    get_picker_bottlenecks,
    get_sku_insights
)


# --------------------------------------------------
# 1. LOAD GEMINI API KEY
# --------------------------------------------------


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# First, try loading the API key from the local environment
api_key = os.getenv("GEMINI_API_KEY")

# If not available, try Streamlit Cloud Secrets
if not api_key:
    try:
        import streamlit as st
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    raise ValueError("Gemini API key not found. Configure .env or Streamlit Secrets.")


# --------------------------------------------------
# 2. INITIALIZE GEMINI
# --------------------------------------------------

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"


# --------------------------------------------------
# 3. DEFINE AGENT TOOLS
# --------------------------------------------------

def overall_performance():
    """Get overall C2P performance, baseline C2P,
    projected C2P, and projected improvement."""
    return get_overall_performance()


def process_bottlenecks():
    """Identify which stages of the C2P process
    contribute most to total processing time."""
    return get_process_bottlenecks()


def pod_bottlenecks():
    """Identify the PODs with the highest average C2P time."""
    return get_pod_bottlenecks()


def hourly_bottlenecks():
    """Identify the hours with the highest average C2P time."""
    return get_hourly_bottlenecks()


def picker_bottlenecks():
    """Identify pickers flagged for investigation
    after adjusting for order complexity."""
    return get_picker_bottlenecks()


def sku_insights():
    """Identify the highest-selling SKUs and
    their demand information."""
    return get_sku_insights()


AGENT_TOOLS = [
    overall_performance,
    process_bottlenecks,
    pod_bottlenecks,
    hourly_bottlenecks,
    picker_bottlenecks,
    sku_insights
]


# --------------------------------------------------
# 4. AGENT INSTRUCTIONS
# --------------------------------------------------

SYSTEM_INSTRUCTION = """
You are QuickCommerce AI Operations Copilot.

C2P means Customer-to-Pigeon-hole:
the time from order creation until the picker
completes picking and scans the pigeon-hole QR code.

You help dark store managers and operations teams
understand C2P performance and improve operations.

You have access to Python analytics tools.

Rules:

1. Use the relevant tools to retrieve numerical data.
2. Never invent KPIs, percentages, or operational results.
3. Clearly distinguish actual synthetic dataset results
   from projected improvement scenarios.
4. Explain the operational reason behind findings
   wherever the available data supports it.
5. Give practical recommendations.
6. Use simple business language.
7. Do not make definitive judgements about individual
   picker performance. Treat flagged pickers as
   investigation priorities.
8. If a question requires data unavailable through
   your tools, clearly state that limitation.
9. Do not claim that projected improvements have
   already been achieved.
"""


# --------------------------------------------------
# 5. ASK THE AI AGENT
# --------------------------------------------------


# Create a persistent Gemini chat session
chat = client.chats.create(
    model=MODEL,
    config=types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=AGENT_TOOLS,
        temperature=0.2
    )
)


def ask_copilot(question):
    response = chat.send_message(question)
    return response.text


# --------------------------------------------------
# 6. COMMAND LINE CHAT
# --------------------------------------------------

if __name__ == "__main__":

    print("\n======================================")
    print(" QUICKCOMMERCE AI OPERATIONS COPILOT")
    print("======================================")

    print("\nAsk your operational questions.")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Copilot: Goodbye!")
            break

        if not question:
            continue

        try:
            answer = ask_copilot(question)

            print("\nCopilot:")
            print(answer)
            print("\n" + "-" * 60 + "\n")

        except Exception as e:
            print("\nError:", str(e))
