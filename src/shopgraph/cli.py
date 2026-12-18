"""Entry point for the shopgraph command."""

import argparse

from dotenv import load_dotenv

from shopgraph.commands import data, evaluation, run


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Constraint-aware LangGraph agent for ShoppingBench")
    subparsers = root.add_subparsers(dest="command", required=True)
    run.register(subparsers)
    evaluation.register_reports(subparsers)
    data.register(subparsers)
    evaluation.register_doctor(subparsers)
    return root


def main() -> None:
    load_dotenv()
    args = parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
