import argparse
import os
import sys
from pathlib import Path

from .agent import Agent, AgentError
from .client import ChatClient, ClientError
from .tools import make_registry


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Loola coding agent in a working directory.")
    parser.add_argument("prompt", help="The coding task to perform")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--context-window", type=int, default=32_768)
    parser.add_argument("--max-output-tokens", type=int, default=2_048)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--mode", choices=("lazy", "baseline", "eager"), default="lazy")
    args = parser.parse_args()

    api_base = os.environ.get("LLM_BASE_URL")
    model = os.environ.get("LLM_MODEL")
    if not api_base or not model:
        parser.error("Set LLM_BASE_URL and LLM_MODEL before starting the agent.")
    if not args.workspace.is_dir():
        parser.error("The working directory does not exist.")

    try:
        client = ChatClient(api_base, os.environ.get("LLM_API_KEY", ""), model)
        agent = Agent(
            client,
            make_registry(args.workspace),
            context_window=args.context_window,
            max_output_tokens=args.max_output_tokens,
            max_turns=args.max_turns,
            mode=args.mode,
        )
        print(agent.run(args.prompt))
    except (AgentError, ClientError, ValueError) as error:
        print(f"Loola: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
