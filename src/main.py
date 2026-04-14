"""CLI entry point for the Acme Dental AI Agent."""

from __future__ import annotations

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from src.agent import create_acme_dental_agent
from src.state import AgentState


def main() -> None:
    load_dotenv()

    step = create_acme_dental_agent()
    state = AgentState()

    # Initial greeting
    state = step(state)
    print(f"Agent: {state.messages[-1].content}\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in {"exit", "quit", "q"}:
            break

        state.messages.append(HumanMessage(content=user_input))
        try:
            state = step(state)
            print(f"Agent: {state.messages[-1].content}\n")
        except Exception as e:  # noqa: BLE001
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
