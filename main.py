from dataclasses import dataclass
import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

@dataclass
class Context:
    user_id: str

@dataclass
class ResponseFormat:
    summary: str
    temperature_celsius: float
    humidity: float

@tool('locate_user', 
      description="Locate the user based on the context.")
def locate_user(runtime: ToolRuntime[Context]):
    if runtime.context is None:
        return "Unknown Location"
    match runtime.context.user_id:
        case "user_123":
            return "New York City"
        case "user_456":
            return "San Francisco"
        case _:
            return "Unknown Location"
        
model = init_chat_model(
    model="gpt-3.5-turbo",
    temperature=0.3)

checkpointer = InMemorySaver()


@tool(
    "get_weather",
    description="Get the current weather for a given city."
)
def get_weather(city: str) -> dict:
    url = "https://wttr.in/{}".format(city)
    try:
        r = requests.get(
            url,
            params={"format": "j1"},
            headers={"User-Agent": "Mozilla/5.0"},  # important for some hosts
            timeout=15,
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"Weather request failed: {e}", "city": city}

agent = create_agent(
    model=model,
    tools=[locate_user, get_weather],
    system_prompt="You are a helpful assistant that provides weather information.",
    context_schema=Context,
    response_format=ResponseFormat,
    checkpointer= checkpointer
)

config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {"messages": [{"role": "user", "content": "What is the weather like?"}]},
    context=Context(user_id="user_123"),
    config=config,
)

# print(response["messages"][-1].content)
print(response['structured_response'])
print(response['structured_response'].summary)
print(response['structured_response'].temperature_celsius  )
