"""CLI: build an activation checklist and print it as JSON."""

from __future__ import annotations

import argparse
import json

from .agent import ActivationAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a site-activation checklist")
    parser.add_argument("--data-dir", default="data/protocol_docs")
    parser.add_argument("--query", default="")
    parser.add_argument("--study-id", default="SYN-2041")
    args = parser.parse_args()
    agent = ActivationAgent(args.data_dir)
    checklist = agent.run(query=args.query, study_id=args.study_id)
    print(json.dumps(checklist.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
