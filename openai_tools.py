from dotenv import load_dotenv
import os
from openai import OpenAI



load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("API_KEY not found")


def get_weather()




    
client = OpenAI(
    api_key=api_key
)

response = client.responses.create(
    model='gpt-4o-mini-2024-07-18',
    instructions="you are a interactive helpful assistant",
    input="what is the weather like in baston",
    tools=functions
)

















