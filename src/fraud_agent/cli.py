"""Commands: train, worker, api."""

import argparse
import json
import logging
from pathlib import Path

from .config import get_settings


def make_worker():
    from .db import make_pool, setup
    from .explain import llm_explainer
    from .model import Scorer
    from .worker import Worker

    s = get_settings()
    pool = make_pool(s.database_url)
    setup(pool)
    explainer = llm_explainer(s.llm_model, s.llm_timeout_s) if s.llm_model else None
    return Worker(pool, s, Scorer(s.model_path), explainer)


def main() -> None:
    parser = argparse.ArgumentParser(prog="fraud-agent")
    parser.add_argument("command", choices=["train", "worker", "api"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    if args.command == "train":
        print(json.dumps(train_model(), indent=2))
    elif args.command == "worker":
        from .telemetry import setup_tracing

        setup_tracing("fraud-worker")
        make_worker().run_forever()
    else:
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)


def train_model() -> dict:
    from .model import train

    path = get_settings().model_path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return train(path)
