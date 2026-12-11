import argparse
import json

from .config import Settings
from .graph import SellerService
from .rag import Index
from .routing import EXAMPLES
from .schemas import Query
from .store import Store


def main():
    parser = argparse.ArgumentParser(description="SellerAI · synthetic marketplace assistant")
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("init", help="Initialize the synthetic SQLite records and policy index")
    subs.add_parser("index", help="Rebuild the policy index")
    subs.add_parser("examples", help="Print sample questions")
    subs.add_parser(
        "recovery-demo", help="Run the isolated offline recovery and memory reuse example"
    )
    subs.add_parser("memory-reset", help="Clear verified experiences for the configured seller")
    query = subs.add_parser("query", help="Run a seller question")
    query.add_argument("question")
    args = parser.parse_args()
    if args.command == "recovery-demo":
        from .recovery_demo import demo_runs

        print(
            json.dumps(
                [
                    {
                        "decision": r.assessment.decision,
                        "recovery": r.recovery.model_dump(mode="json"),
                    }
                    for r in demo_runs()
                ],
                indent=2,
            )
        )
        return
    settings = Settings()
    if args.command == "examples":
        print("\n".join(EXAMPLES))
    elif args.command in ("init", "index"):
        if args.command == "init":
            Store(settings.home)
        index = Index.load(settings, rebuild=args.command == "index")
        print(f"{len(index.rows)} synthetic policy passages available in {settings.home}")
    elif args.command == "memory-reset":
        from .memory import ExperienceMemory

        print(
            f"Removed {ExperienceMemory(settings, '').reset()} verified lessons for the configured seller."
        )
    else:
        print(
            SellerService(settings).query(Query(question=args.question)).model_dump_json(indent=2)
        )


if __name__ == "__main__":
    main()
