import requests
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from langchain.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv()

model = init_chat_model(
    model="mistral-medium-2508",
    temperature=0.1
)

# conversation = [
#     SystemMessage(content="You are a helpful assistant for questions regarding programming."),
#     HumanMessage(content="What is python?"),
#     AIMessage(content="Python is a high-level, interpreted programming language known for its readability and versatility."   ),
#     HumanMessage(content="Who created python?")
# ]
# response = model.invoke(conversation)

# response = model.invoke('What is python?')

for chunk in model.stream("Explain what is python"):
    print(chunk.text, end= '', flush    =True)
# print(response)
# print(response.content)