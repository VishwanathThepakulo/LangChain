import os 
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool 
from pathlib import Path
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
import subprocess
import sys

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
     raise ValueError("API KEY not found")

@tool
def read_file(file_input):
    """Read and return the contents of an existing text file."""
    file_path = Path(file_input)
    if not file_path.exists():
        raise ValueError(f"Error: The file at '{file_path}' does not exist.")
    elif not file_path.is_file():
        raise ValueError(f"Error: '{file_path}' is a directory, not a file.")
    else:
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
                print("\n--------File content------------------")
                print(content)
                return content
        except UnicodeDecodeError:
            print("Error: Could not read file as UTF-8 text (it might be a binary file).")
        except Exception as e:
            print(f"An error occurred while reading the file: {e}")
            
@tool
def write_file(file_input: str, content: str) -> str:
    """Write modified code to an existing file."""
    file_path = Path(file_input)

    if not file_path.exists():
        raise ValueError("File does not exist")

    if not file_path.is_file():
        raise ValueError("Path is not a file")

    file_path.write_text(content, encoding="utf-8")
    return "File updated successfully"

@tool
def run_code(script_path):
    """Execute a Python script and return its output."""
    command = [sys.executable, script_path]
    if Path(script_path).name == "lc_tools.py":
        command.append("--test")
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=20
    )
    return (
        f"Exit code: {result.returncode}\n"
        f"Output: {result.stdout}\n"
        f"Errors: {result.stderr}"
    )

@tool
def addition(a: float, b: float) -> float:
    """Return the sum of two numbers a and b."""
    return a + b

SYSTEM_PROMPT = """
You are a self-editing Python coding agent.

Your job is to:
1. Read the existing Python code before making changes.
2. Understand the user's requested modifications.
3. Edit the code according to the user's requirements.
4. Save the modified code using the write_file tool.
5. Run the modified code using the run_code tool.
6. Check the execution output and errors.
7. If errors occur, fix the code and run it again.
8. Explain what changes you made and whether the code ran successfully.

Always inspect the existing code before editing.
Do not make unrelated changes.
Never claim the code works unless you have executed it
and checked the actual result.
"""

def build_agent():
    model = init_chat_model(
    'gpt-4o',
    model_provider='openai',
    api_key=api_key,
    temperature=0.7
    )
    checkpointer = InMemorySaver()
    return create_agent(
        model=model,
        tools=[read_file, write_file, run_code, addition],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer
    )


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        build_agent()
        print("OK: lc_tools.py loaded and agent built, no errors")
        return
    agent = build_agent()
    config = {"configurable": {"thread_id": "lc-demo-1"}}
    user_text = input("Enter a prompt : ")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_text}]},
        config=config,
    )
    print(result["messages"][-1].content)

if __name__ == "__main__":
    main()
