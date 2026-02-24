import uuid
from datetime import datetime
from typing import Literal, Optional
import re
import os

from pydantic import BaseModel, Field

from langchain_core.runnables import RunnableConfig
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from langchain_openai import ChatOpenAI

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.store.base import BaseStore

from tavily import TavilyClient
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

model = ChatOpenAI(model="gpt-4o", temperature=0)

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
slack_client = WebClient(token=os.getenv("SLACK_BOT_TOKEN"))


class AgentState(MessagesState):
    detected_platforms: list[str] = []
    approval_granted: bool = False
    awaiting_approval: bool = False
    is_multi_step_task: bool = False
    completed_tools: list[str] = []

    user_id: str = "default_user"
    user_preferences: dict = {}


class GoogleSearch(BaseModel):
    query: str = Field(description="The search query to execute")


class SendEmail(BaseModel):
    to: str = Field(description="Email recipient")
    subject: str = Field(description="Email subject")
    body: str = Field(description="Email body")


class SearchEmails(BaseModel):
    query: str = Field(description="Search query")


class SendSlackMessage(BaseModel):
    channel: str = Field(description="Slack channel or user")
    message: str = Field(description="Message content")


class SearchSlackMessages(BaseModel):
    query: str = Field(description="Search query")


SENSITIVE_TOOLS = {"SendEmail", "SendSlackMessage"}


def load_memory(state: AgentState, store: BaseStore) -> dict:
    user_id = state.get("user_id", "default_user")
    namespace = ("user_memory", user_id)

    memories = store.search(namespace)

    user_preferences = {}

    if memories:
        memory_data = memories[0].value
        user_preferences = {
            "default_email": memory_data.get("default_email"),
            "preferred_platforms": memory_data.get("preferred_platforms", []),
            "common_contacts": memory_data.get("common_contacts", []),
            "past_searches": memory_data.get("past_searches", [])
        }
        print(f"Loaded memory for user {user_id}")
        print(f"Preferences: {user_preferences}")
    else:
        print(f"No existing memory for user {user_id}")

    return {
        "user_preferences": user_preferences,
        "user_id": user_id
    }


def analyze_input(state: AgentState) -> dict:
    if not state.get("messages") or len(state["messages"]) == 0:
        print("No messages found, defaulting to google")
        return {"detected_platforms": ["google"]}

    user_message = state["messages"][-1].content
    message_lower = user_message.lower()

    platforms = set()

    if any(phrase in message_lower for phrase in ["send email to", "email to", "send it to"]) and "@" in user_message:
        if any(phrase in message_lower for phrase in ["search", "find", "look up"]):
            platforms = {"google", "gmail"}
            print(f"Fast path detected platforms: {list(platforms)} (Multi-step task)")
            return {"detected_platforms": list(platforms), "is_multi_step_task": True}
        else:
            platforms = {"gmail"}
        print(f"Fast path detected platforms: {list(platforms)}")
        return {"detected_platforms": list(platforms)}

    if any(phrase in message_lower for phrase in ["send slack", "slack message", "post to slack"]):
        if any(phrase in message_lower for phrase in ["search", "find", "look up"]):
            platforms = {"google", "slack"}
            print(f"Fast path detected platforms: {list(platforms)} (Multi-step task)")
            return {"detected_platforms": list(platforms), "is_multi_step_task": True}
        else:
            platforms = {"slack"}
        print(f"Fast path detected platforms: {list(platforms)}")
        return {"detected_platforms": list(platforms)}

    if any(phrase in message_lower for phrase in ["search the web", "google search", "search online for"]):
        platforms = {"google"}
        print(f"Fast path detected platforms: {list(platforms)}")
        return {"detected_platforms": list(platforms)}

    print("Ambiguous query, using AI analysis...")

    analysis_prompt = f"""Determine which platforms are needed for this request.

Request: "{user_message}"

Platforms:
- google: web search, online information
- gmail: send/search emails
- slack: send/search Slack messages

Respond with ONLY comma-separated platform names: google, gmail, and/or slack."""

    try:
        response = model.invoke([HumanMessage(content=analysis_prompt)])
        platforms_str = response.content.strip().lower()
        platforms = {p.strip() for p in platforms_str.split(',') if p.strip() in ['google', 'gmail', 'slack']}

        if not platforms:
            platforms = {'google'}

        print(f"AI detected platforms: {list(platforms)}")
        return {"detected_platforms": list(platforms)}

    except Exception as e:
        print(f"AI analysis failed: {e}")
        return {"detected_platforms": ["google"]}


def clean_messages_for_llm(messages: list) -> list:
    """
    Remove approval messages that break the tool_call sequence.
    OpenAI requires: AIMessage(with tool_calls) → ToolMessage(s)
    We need to filter out HumanMessages that contain approval keywords.
    """
    cleaned = []
    approval_keywords = ["approve", "yes", "ok", "proceed", "reject", "no", "cancel"]

    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            msg_lower = msg.content.lower().strip()
            # თუ უბრალოდ თანხმობაა
            if len(msg_lower) < 50 and any(keyword in msg_lower for keyword in approval_keywords):
                # თუ რამე დამატებითი ტასკები მოყვება
                if i > 0 and hasattr(messages[i - 1], 'tool_calls') and messages[i - 1].tool_calls:
                    print(f"Filtering out approval message: '{msg.content}'")
                    continue

        cleaned.append(msg)

    return cleaned


def agent_coordinator(state: AgentState, store: BaseStore) -> dict:
    user_prefs = state.get("user_preferences", {})
    completed_tools = state.get("completed_tools", [])
    is_multi_step = state.get("is_multi_step_task", False)

    tool_map = {
        "google": [GoogleSearch],
        "gmail": [SendEmail, SearchEmails],
        "slack": [SendSlackMessage, SearchSlackMessages]
    }

    selected_tools = []
    for platform in state.get("detected_platforms", []):
        selected_tools.extend(tool_map.get(platform, []))

    memory_context = ""
    if user_prefs:
        memory_context = f"""
User's saved preferences:
- Default email: {user_prefs.get('default_email', 'Not set')}
- Preferred platforms: {', '.join(user_prefs.get('preferred_platforms', [])) or 'None'}
- Common contacts: {', '.join(user_prefs.get('common_contacts', [])) or 'None'}

Use these preferences when relevant.
"""

    multi_step_context = ""
    if is_multi_step:
        if "GoogleSearch" in completed_tools:
            multi_step_context = """
MULTI-STEP TASK IN PROGRESS:
- You have ALREADY completed the search step
- Now you MUST call the SendEmail or SendSlackMessage tool
- Use the search results from the previous message to compose the email/message body
- Include all relevant information from the search results
"""
        else:
            multi_step_context = """
MULTI-STEP TASK DETECTED:
- First, call ONLY GoogleSearch
- DO NOT call any other tools yet
- Wait for search results before proceeding
"""

    system_msg = f"""You are a helpful assistant with access to multiple platforms.

{memory_context}

CRITICAL RULES FOR TOOL USAGE:
1. **Sequential Execution**: For multi-step tasks (search + email, search + slack), you MUST complete them step-by-step:
   - Step 1: Call ONLY the search tool first
   - Step 2: Wait for search results to come back
   - Step 3: Then call the email/slack tool with the results in the body

2. **ONE TOOL AT A TIME**: When you need to perform multiple actions, call only ONE tool per turn. Never call GoogleSearch and SendEmail simultaneously.

3. **Use Tool Results**: After receiving search results, examine them carefully and include them in the email body.

4. **Handle Empty Results**: If search returns no useful information, still send the email but mention "No relevant information found for [query]".

{multi_step_context}

Available platforms: {', '.join(state.get('detected_platforms', []))}
Completed tools: {', '.join(completed_tools) if completed_tools else 'None yet'}

Example workflow for "search Tbilisi history and email it":
Turn 1: Call GoogleSearch only → get results
Turn 2: Call SendEmail with search results in body → send email
"""
    cleaned_messages = clean_messages_for_llm(state["messages"])

    if not selected_tools:
        response = model.invoke([
            SystemMessage(content=system_msg),
            *cleaned_messages
        ])
        return {"messages": [response]}

    agent_with_tools = model.bind_tools(selected_tools)

    response = agent_with_tools.invoke([
        SystemMessage(content=system_msg),
        *cleaned_messages
    ])

    return {"messages": [response]}


def human_feedback(state: AgentState) -> dict:
    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls if hasattr(last_message, 'tool_calls') else []

    if not tool_calls:
        return {}

    actions = []
    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        args = tool_call["args"]

        if tool_name == "GoogleSearch":
            actions.append(f"Google search for: '{args.get('query')}'")
        elif tool_name == "SendEmail":
            to = args.get('to', 'unknown')
            subject = args.get('subject', 'No subject')
            body = args.get('body', '')
            body_preview = body[:150] + "..." if len(body) > 150 else body
            word_count = len(body.split())
            actions.append(f"""Send email:
   To: {to}
   Subject: {subject}
   Body preview: {body_preview}
   (Total: {word_count} words)""")
        elif tool_name == "SearchEmails":
            actions.append(f"Search emails for: '{args.get('query')}'")
        elif tool_name == "SendSlackMessage":
            channel = args.get('channel', 'unknown')
            message = args.get('message', '')
            msg_preview = message[:100] + "..." if len(message) > 100 else message
            actions.append(f"""Send Slack message:
   Channel: {channel}
   Message: {msg_preview}""")
        elif tool_name == "SearchSlackMessages":
            actions.append(f"Search Slack for: '{args.get('query')}'")

    approval_msg = f"""I want to perform the following actions:

{chr(10).join(actions)}

Please respond with:
- 'approve' or 'yes' to proceed
- 'reject' or 'no' to cancel"""

    print("\n" + "=" * 60)
    print(approval_msg)
    print("=" * 60 + "\n")

    return {
        "awaiting_approval": True
    }


def check_approval(state: AgentState) -> dict:
    last_human_msg = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            last_human_msg = msg.content.lower()
            break

    if not last_human_msg:
        return {"approval_granted": False}

    print(f"Human response: '{last_human_msg}'")

    if any(word in last_human_msg for word in ["approve", "yes", "ok", "proceed", "sure", "go ahead"]):
        print("APPROVED")
        return {
            "approval_granted": True,
            "awaiting_approval": False
        }
    else:
        print("REJECTED")

        cancellation_messages = []

        for msg in reversed(state["messages"]):
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                for tool_call in msg.tool_calls:
                    cancellation_messages.append(
                        ToolMessage(
                            content="Action cancelled by user.",
                            tool_call_id=tool_call["id"]
                        )
                    )
                break

        cancellation_messages.append(
            AIMessage(content="Action cancelled. What else can I help you with?")
        )

        return {
            "approval_granted": False,
            "awaiting_approval": False,
            "messages": cancellation_messages
        }


def send_gmail_via_smtp(to: str, subject: str, body: str) -> str:
    try:
        sender_email = os.getenv("GMAIL_ADDRESS")
        sender_password = os.getenv("GMAIL_APP_PASSWORD")

        if not sender_email or not sender_password:
            return "Gmail credentials not configured. Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD"

        msg = MIMEMultipart()
        msg['From'] = sender_email
        msg['To'] = to
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))

        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, to, msg.as_string())
        server.quit()

        return f"Email sent successfully to {to}!"
    except Exception as e:
        return f"Failed to send email: {str(e)}"


def execute_tools(state: AgentState) -> dict:
    tool_message = None
    for msg in reversed(state["messages"]):
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            tool_message = msg
            break

    if not tool_message:
        return {}

    results = []
    completed_tools = list(state.get("completed_tools", []))

    for tool_call in tool_message.tool_calls:
        tool_name = tool_call["name"]
        args = tool_call["args"]

        if tool_name not in completed_tools:
            completed_tools.append(tool_name)

        if tool_name == "GoogleSearch":
            query = args.get("query", "")

            try:
                search_results = tavily_client.search(query, max_results=5)
                results_list = search_results.get('results', [])

                if not results_list:
                    result = f"Web search for '{query}' returned no results.\n\nNo relevant information was found for this query."
                    print(f"Tavily search returned 0 results for: {query}")
                else:
                    result = f"Web search results for '{query}':\n\n"
                    for i, item in enumerate(results_list, 1):
                        title = item.get('title', 'No title')
                        content = item.get('content', 'No content')
                        url = item.get('url', '')
                        result += f"{i}. **{title}**\n{content}\n{url}\n\n"

                    print(f"Executed Tavily search: {query} - Found {len(results_list)} results")

            except Exception as e:
                result = f"Search failed: {str(e)}\n\nMake sure TAVILY_API_KEY is set"
                print(f"Tavily search error: {e}")

            results.append(ToolMessage(
                content=result,
                tool_call_id=tool_call["id"]
            ))

        elif tool_name == "SendEmail":
            to = args.get("to", "")
            subject = args.get("subject", "No subject")
            body = args.get("body", "")

            result = send_gmail_via_smtp(to, subject, body)
            print(f"Email result: {result}")

            results.append(ToolMessage(
                content=result,
                tool_call_id=tool_call["id"]
            ))

        elif tool_name == "SearchEmails":
            query = args.get("query", "")
            result = f"Email search not implemented (requires Gmail API OAuth)"
            results.append(ToolMessage(
                content=result,
                tool_call_id=tool_call["id"]
            ))

        elif tool_name == "SendSlackMessage":
            channel = args.get("channel", "")
            message = args.get("message", "")

            try:
                slack_client.chat_postMessage(channel=channel, text=message)
                result = f"Slack message sent to {channel}!"
                print(f"Sent Slack message to: {channel}")

            except SlackApiError as e:
                result = f"Slack error: {e.response['error']}"
                print(f"Slack error: {e}")
            except Exception as e:
                result = f"Failed: {str(e)}"

            results.append(ToolMessage(
                content=result,
                tool_call_id=tool_call["id"]
            ))

        elif tool_name == "SearchSlackMessages":
            query = args.get("query", "")
            result = f"Slack search not implemented yet"
            results.append(ToolMessage(
                content=result,
                tool_call_id=tool_call["id"]
            ))

    return {"messages": results, "completed_tools": completed_tools}


def save_memory(state: AgentState, store: BaseStore) -> dict:
    user_id = state.get("user_id", "default_user")
    namespace = ("user_memory", user_id)

    existing_prefs = state.get("user_preferences", {})

    new_patterns = extract_patterns(state["messages"])

    updated_prefs = {**existing_prefs, **new_patterns}
    updated_prefs["last_updated"] = datetime.now().isoformat()

    store.put(namespace, "preferences", updated_prefs)

    print(f"Saved memory for user {user_id}")
    print(f"Updated preferences: {updated_prefs}")

    return {}


def extract_patterns(messages: list) -> dict:
    patterns = {}

    for msg in messages:
        content = msg.content.lower() if hasattr(msg, 'content') else str(msg)

        emails = re.findall(r'[\w\.-]+@[\w\.-]+\.\w+', content)
        if emails and 'default_email' not in patterns:
            patterns['default_email'] = emails[0]

        if 'google' in content or 'search' in content:
            patterns.setdefault('preferred_platforms', []).append('google')
        if 'slack' in content:
            patterns.setdefault('preferred_platforms', []).append('slack')
        if 'email' in content or 'gmail' in content:
            patterns.setdefault('preferred_platforms', []).append('gmail')

    if 'preferred_platforms' in patterns:
        patterns['preferred_platforms'] = list(set(patterns['preferred_platforms']))

    return patterns


def route_from_agent(state: AgentState) -> Literal["human_feedback", "save_memory"]:
    last_message = state["messages"][-1]

    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        print("Agent called tools, requesting approval")
        return "human_feedback"

    print("Task complete, saving memory")
    return "save_memory"


def route_after_check(state: AgentState) -> Literal["execute_tools", "agent_coordinator"]:
    if not state.get("approval_granted"):
        print("Rejected, returning to agent")
        return "agent_coordinator"

    print("Approved, executing tools")
    return "execute_tools"


builder = StateGraph(AgentState)

builder.add_node("load_memory", load_memory)
builder.add_node("analyze_input", analyze_input)
builder.add_node("agent_coordinator", agent_coordinator)
builder.add_node("human_feedback", human_feedback)
builder.add_node("check_approval", check_approval)
builder.add_node("execute_tools", execute_tools)
builder.add_node("save_memory", save_memory)

builder.add_edge(START, "load_memory")
builder.add_edge("load_memory", "analyze_input")
builder.add_edge("analyze_input", "agent_coordinator")

builder.add_conditional_edges(
    "agent_coordinator",
    route_from_agent,
    {
        "human_feedback": "human_feedback",
        "save_memory": "save_memory"
    }
)

builder.add_edge("human_feedback", "check_approval")

builder.add_conditional_edges(
    "check_approval",
    route_after_check,
    {
        "execute_tools": "execute_tools",
        "agent_coordinator": "agent_coordinator"
    }
)

builder.add_edge("execute_tools", "agent_coordinator")

builder.add_edge("save_memory", END)

compiled_graph = builder
