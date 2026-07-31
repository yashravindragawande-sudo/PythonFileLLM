"""
LLM-powered file assistant that uses fs_tools via function/tool calling.

Supports OpenAI and Anthropic providers. Configure via environment variables.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Callable

from fs_tools import list_files, read_file, search_in_file, write_file

ToolHandler = Callable[..., Any]

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a resume file (PDF, TXT, or DOCX) and return its text content and metadata.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Path to the file to read.",
                    }
                },
                "required": ["filepath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in a directory with optional extension filter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Directory path to list files from.",
                    },
                    "extension": {
                        "type": "string",
                        "description": "Optional file extension filter, e.g. '.pdf' or '.txt'.",
                    },
                },
                "required": ["directory"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a file. Creates parent directories if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Destination file path.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Text content to write.",
                    },
                },
                "required": ["filepath", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_file",
            "description": "Search for a keyword in a file (case-insensitive) and return matches with context.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Path to the file to search.",
                    },
                    "keyword": {
                        "type": "string",
                        "description": "Keyword or phrase to search for.",
                    },
                },
                "required": ["filepath", "keyword"],
            },
        },
    },
]

TOOL_HANDLERS: dict[str, ToolHandler] = {
    "read_file": read_file,
    "list_files": list_files,
    "write_file": write_file,
    "search_in_file": search_in_file,
}

SYSTEM_PROMPT = """You are a helpful file system assistant for managing and analyzing resume files.

You have access to tools for reading, listing, writing, and searching files.
Supported resume formats: PDF, TXT, DOCX.

Guidelines:
- Use list_files to discover files before reading multiple resumes.
- Use search_in_file to find specific skills or keywords.
- When asked to summarize a resume, read it first, then use write_file to save the summary.
- Always use relative paths from the project root when possible (e.g., 'resumes/resume_john_doe.txt').
- Be concise and actionable in your responses.
"""


def execute_tool(name: str, arguments: dict[str, Any]) -> str:
    """Execute a tool by name and return JSON-serialized result."""
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        result = handler(**arguments)
        return json.dumps(result, indent=2, default=str)
    except TypeError as exc:
        return json.dumps({"error": f"Invalid arguments for {name}: {exc}"})
    except Exception as exc:
        return json.dumps({"error": str(exc)})


def _anthropic_tool_schemas() -> list[dict[str, Any]]:
    """Convert OpenAI-style tool defs to Anthropic tool format."""
    schemas = []
    for tool in TOOL_DEFINITIONS:
        fn = tool["function"]
        schemas.append(
            {
                "name": fn["name"],
                "description": fn["description"],
                "input_schema": fn["parameters"],
            }
        )
    return schemas


class OpenAIAssistant:
    """LLM assistant using OpenAI function calling."""

    def __init__(self, model: str | None = None, max_tool_rounds: int = 10) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("openai package required. Install with: pip install openai") from exc

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set.")

        self.client = OpenAI(api_key=api_key)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.max_tool_rounds = max_tool_rounds

    def chat(self, user_message: str) -> str:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]

        for _ in range(self.max_tool_rounds):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
            )
            message = response.choices[0].message

            if message.tool_calls:
                messages.append(message.model_dump())
                for tool_call in message.tool_calls:
                    fn_name = tool_call.function.name
                    fn_args = json.loads(tool_call.function.arguments or "{}")
                    result = execute_tool(fn_name, fn_args)
                    print(f"\n[Tool Call] {fn_name}({json.dumps(fn_args)})\n")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result,
                        }
                    )
                continue

            return message.content or "No response generated."

        return "Reached maximum tool call rounds without a final answer."


class AnthropicAssistant:
    """LLM assistant using Anthropic tool use."""

    def __init__(self, model: str | None = None, max_tool_rounds: int = 10) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "anthropic package required. Install with: pip install anthropic"
            ) from exc

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is not set.")

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
        self.max_tool_rounds = max_tool_rounds

    def chat(self, user_message: str) -> str:
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]

        for _ in range(self.max_tool_rounds):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=_anthropic_tool_schemas(),
                messages=messages,
            )

            tool_uses = [block for block in response.content if block.type == "tool_use"]
            text_blocks = [block.text for block in response.content if block.type == "text"]

            if not tool_uses:
                return "\n".join(text_blocks) if text_blocks else "No response generated."

            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for tool_use in tool_uses:
                result = execute_tool(tool_use.name, tool_use.input)
                print(f"\n[Tool Call] {tool_use.name}({json.dumps(tool_use.input)})\n")
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use.id,
                        "content": result,
                    }
                )

            messages.append({"role": "user", "content": tool_results})

        return "Reached maximum tool call rounds without a final answer."


def create_assistant(provider: str | None = None):
    """Factory to create the configured LLM assistant."""
    selected = (provider or os.getenv("LLM_PROVIDER", "openai")).lower()
    if selected == "anthropic":
        return AnthropicAssistant()
    if selected == "openai":
        return OpenAIAssistant()
    raise ValueError(f"Unsupported LLM provider: {selected}. Use 'openai' or 'anthropic'.")


def run_interactive() -> None:
    """Run an interactive chat loop."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    print("LLM File Assistant")
    print("=" * 50)
    print("Example queries:")
    print('  - "Read all resumes in the resumes folder"')
    print('  - "Find resumes mentioning Python experience"')
    print('  - "Create a summary file for resume_john_doe.txt"')
    print('Type "quit" or "exit" to stop.\n')

    try:
        assistant = create_assistant()
    except (ValueError, ImportError) as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        print("\nAssistant: ", end="", flush=True)
        try:
            response = assistant.chat(user_input)
            print(response)
        except Exception as exc:
            print(f"Error: {exc}")


def run_query(query: str, provider: str | None = None) -> str:
    """Run a single query and return the assistant response."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    assistant = create_assistant(provider)
    return assistant.chat(query)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        print(run_query(q))
    else:
        run_interactive()
