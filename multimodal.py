from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

load_dotenv()

model = init_chat_model("gpt-4o-mini", temperature=0.3)

messages = [
    HumanMessage(
        content=[
            {"type": "text", "text": "Describe the image in 1 sentence"},
            {"type": "image_url", "image_url": {"url": "https://raw.githubusercontent.com/mdn/learning-area/main/html/multimedia-and-embedding/images-in-html/dinosaur_small.jpg"}},
        ]
    )
]

response = model.invoke(messages)
print(response.content)
