from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent

# ✅ correct import for many versions
from langchain_core.tools import create_retriever_tool

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

texts = [
    "LangChain is a framework for developing applications powered by language models.",
    "It enables developers to build applications that can understand and generate natural language.",
    "LangChain provides tools and abstractions to work with language models effectively.",
    "With LangChain, developers can create chatbots, question-answering systems, and more.",
    "Pears taste sweet and juicy when ripe.",
]

vector_store = FAISS.from_texts(texts, embeddings)

retriever = vector_store.as_retriever(search_kwargs={"k": 2})

retriever_tool = create_retriever_tool(
    retriever,
    name="langchain_retriever",
    description="Use this to answer questions about LangChain from the provided texts."
)

model = init_chat_model("gpt-4o-mini", temperature=0.2)

agent = create_agent(
    model="gpt-3.5-turbo",
    tools=[retriever_tool],
)

result = agent.invoke({
    "messages": [
        {
            "role": "system",
            "content": "You are a helpful assistant that provides information about the LangChain framework."
        },
        {
            "role": "user",
            "content": "What is LangChain?"
        }
    ]
})

print(result["messages"][-1].content)

