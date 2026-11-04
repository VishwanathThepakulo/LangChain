# What is init_chat_model()
# init_chat_model() is a unified function which is used to initilize the different LLM providers
# simply it provides common interface to initilize every chat model 

# Parameter	        Purpose
# model	            Model name
# model_provider	Provider name
# temperature	    Controls response randomness
# api_key	        Provider API key (optional if configured through environment)
# timeout	        Request timeout
# max_tokens	    Maximum output tokens, depending on model support


# Internally, LangChain selects the appropriate provider integration and creates the corresponding chat model.

# Important: init_chat_model() doesn't create a new LLM. It initializes an existing model through its provider integration.






from langchain.chat_models import init_chat_model
# from langchain.chat_models import

from dotenv import load_dotenv
import os 
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("Api key not found")


# model = init_chat_model(
#     "openai/gpt-oss-120b",
#     model_provider='groq',
#     api_key=api_key
# )

# response = model.invoke("hi")

# Important concept: Dynamic model initialization
# One more useful feature!

# You can create a configurable model where the actual model is selected at runtime.


model = init_chat_model(
    api_key=api_key,
    configurable_fields=('model', 'model_provider')
)

response = model.invoke("Hi",
                            config={
        "configurable": {
            "model": "openai/gpt-oss-120b",
            'model_provider':'groq'
        }
    })
print(response)
print("=========================")
print(response.content)
print("=========================")
print(response.tool_calls)
print("=========================")
print(response.usage_metadata.get("output_token_details"))




# "init_chat_model() is a unified model initialization function provided by LangChain. It allows developers to initialize chat models from different providers, such as OpenAI, Anthropic, Google, and Groq, using a common interface. It reduces provider-specific initialization code and makes model configuration and switching easier. Internally, it uses the corresponding provider integration to create the chat model."
# Remember this
# ChatOpenAI = OpenAI-specific model class.

# init_chat_model() = Unified function to initialize supported chat models from different providers.

# One important clarification: init_chat_model() is for chat models, not embedding models. Embeddings require their own integration and initialization interface.





print("---------------------")



class Calculator:
    def invoke(self, number):
        return number * 2

calculator = Calculator()

result = calculator.invoke(10)

print(result)  # 20

class ChatModel:

    def invoke(self, prompt):
        print(self)
        print(prompt)


model = ChatModel()

model.invoke("Explain RAG")


# model.invoke("Explain RAG") == ChatModel.invoke(model, "Explain RAG")

# Notice the difference?
# - model → Automatically passed as self.
# - "Explain RAG" → Passed as prompt.



# class Employee:

#     def __init__(self, name):
#         self.name = name

#     def introduce(self):
#         print(f"My name is {self.name}")


# emp1 = Employee("Vishwa")
# emp2 = Employee("Rahul")

# emp1.introduce() # emp1.introduce() == Employee.introduce(emp1)
# emp2.introduce()


# print("3333333333333333333333333333333333333")
# class Demo:
#     def show(self):
#         print("Hello")


# obj = Demo()

# print(obj.show)
# print(Demo.show)













