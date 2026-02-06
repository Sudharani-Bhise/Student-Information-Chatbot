from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.structured_output import ToolStrategy
from dotenv import load_dotenv
load_dotenv()

# 1️⃣ SYSTEM PROMPT (ROLE + RULES)
SYSTEM_PROMPT = """You are an expert student information assistant.

You have access to two tools:

- get_student_details: use this to get details about a student
- get_student_year: use this to get the academic year of the student

If a user asks about a student, make sure you know the student name.
If the year is not mentioned, use the get_student_year tool.
"""

# 2️⃣ CONTEXT SCHEMA (USER / STUDENT INFO)
@dataclass
class Context:
    """Custom runtime context schema."""
    stud_id:str

# 3️⃣ TOOLS
@tool
def get_student_name(name:str)->str:
    """Get basic details about a student."""
    return f"{name} is studying B.Tech in Computer Engineering."

@tool
def get_student_year(runtime:ToolRuntime[Context])->str:
    """Retrieve Student information based on Student ID."""
    stud_id=runtime.context.stud_id
    return "Final Year" if stud_id=="201" else "3rd Year"

# 4️⃣ CONFIGURE MODEL (BRAIN)
model=init_chat_model(
    "llama3-70b-8192",
    model_provider="groq",
    temperature=0
)

# 5️⃣ STRUCTURED OUTPUT (FIXED RESPONSE FORMAT)
@dataclass
class ResponseFormat:
    """Response Schema for the agent."""
    student_summary:str
    academic_year:str|None=None

# 6️⃣ MEMORY (CONVERSATION CONTINUITY)
checkpointer=InMemorySaver()


# 7️⃣ CREATE AGENT (ASSEMBLY)
agent=create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT,
    tools=[get_student_name,get_student_year],
    context_schema=Context,
    response_format=ToolStrategy(ResponseFormat),
    checkpointer=checkpointer
)

# 8️⃣ RUN AGENT
config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {"messages": [{"role": "user", "content": "Tell me about student Riya"}]},
    config=config,
    context=Context(stud_id="201")
)

print(response["structured_response"])

# 9️⃣ CONTINUE CONVERSATION (MEMORY CHECK)
response = agent.invoke(
    {"messages": [{"role": "user", "content": "thank you"}]},
    config=config,
    context=Context(stud_id="201")
)

print(response["structured_response"])