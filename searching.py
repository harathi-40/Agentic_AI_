import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from tavily import TavilyClient

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

# Load Environment Variables
load_dotenv()

# LLM
llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0
)

# Tavily Client
tavily = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

# -----------------------------
# Web Search Function
# -----------------------------
def search_web(query: str, max_results: int = 5) -> dict:
    """Search the web using Tavily."""

    response = tavily.search(
        query=query,
        search_depth="basic",
        max_results=max_results,
        include_answer=True
    )

    return {
        "query": query,
        "answer": response.get("answer"),
        "results": response.get("results", [])
    }

# -----------------------------
# Tool
# -----------------------------
@tool
def search_web_tool(query: str) -> str:
    """Search the web for latest information."""

    result = search_web(query)

    refined_results = []

    for item in result["results"]:
        refined_results.append(
            f"""
Title: {item.get("title")}
URL: {item.get("url")}
Content: {item.get("content")}
"""
        )

    return "\n".join(refined_results)

# Tool List
tools = [search_web_tool]

# Bind Tools to LLM
llm_with_tools = llm.bind_tools(tools)

# -----------------------------
# User Question
# -----------------------------
user_question = (
    "Natural star nani new movie Paradise movie updates and clear synopsis"
)

messages = [
    HumanMessage(content=user_question)
]

# -----------------------------
# First LLM Call
# -----------------------------
response = llm_with_tools.invoke(messages)

print("\n=== AI Response 1 ===")
print(response)

# Add AI response
messages.append(response)

# -----------------------------
# Execute Tool Calls
# -----------------------------
if response.tool_calls:

    for tool_call in response.tool_calls:

        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        print("\n=== Tool Call ===")
        print("Tool:", tool_name)
        print("Args:", tool_args)

        if tool_name == "search_web_tool":

            tool_output = search_web_tool.invoke(tool_args)

            print("\n=== Tool Output ===")
            print(tool_output)

            messages.append(
                ToolMessage(
                    content=tool_output,
                    tool_call_id=tool_id
                )
            )

# -----------------------------
# Final LLM Response
# -----------------------------
final_response = llm_with_tools.invoke(messages)

print("\n=== Final Response ===")
print(final_response.content)