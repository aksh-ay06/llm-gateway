"""Command line: serve the gateway, run a mock upstream, check a config, hash a key."""

from __future__ import annotations

import argparse
import hashlib
import logging
import secrets
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="llm-gateway")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the gateway")
    s.add_argument("--config", default="config/gateway.yaml")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--workers", type=int, default=1,
                   help="keep at 1: caches, budgets and breakers live in process memory")
    s.add_argument("--log-level", default="info")

    c = sub.add_parser("check-config", help="validate a config and report unset keys")
    c.add_argument("--config", default="config/gateway.yaml")

    sub.add_parser("new-key", help="print a new random app key and its SHA-256 (for key_sha256)")
    h = sub.add_parser("hash-key", help="print the SHA-256 of a key read from stdin")
    h.add_argument("--stdin", action="store_true", default=True)

    sub.add_parser("mock", help="run a mock Anthropic upstream (see llm-gateway mock --help)", add_help=False)

    args, rest = p.parse_known_args(argv)
    if args.cmd == "mock":
        from .mock_upstream import main as mock_main

        sys.argv = ["llm-gateway mock", *rest]
        mock_main()
        return 0
    if rest:
        p.error(f"unrecognized arguments: {' '.join(rest)}")

    from .config import ConfigError, load_config

    if args.cmd == "new-key":
        key = "gw-" + secrets.token_urlsafe(32)
        print(f"key:        {key}\nkey_sha256: {hashlib.sha256(key.encode()).hexdigest()}")
        return 0
    if args.cmd == "hash-key":
        key = sys.stdin.readline().strip()
        if not key:
            print("no key on stdin", file=sys.stderr)
            return 2
        print(hashlib.sha256(key.encode()).hexdigest())
        return 0
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if args.cmd == "check-config":
        problems = cfg.check_runtime_keys()
        for prob in problems:
            print(f"warning: {prob}")
        try:
            from .prompts import PromptRegistry

            PromptRegistry(cfg.prompts_dir, cfg.prompts)
        except Exception as e:  # GatewayError
            print(f"prompt error: {e}", file=sys.stderr)
            return 2
        print(f"ok: {len(cfg.upstreams)} upstreams, {len(cfg.apps)} apps, {len(cfg.prompts)} prompt policies")
        return 0

    import uvicorn

    from .app import create_app

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.workers != 1:
        print("error: run one worker per gateway: caches, budgets and circuit breakers live in process "
              "memory, so workers would each enforce the whole budget. Scale with more gateway instances "
              "behind a load balancer and per-instance budgets.", file=sys.stderr)
        return 2
    uvicorn.run(create_app(cfg), host=args.host, port=args.port, log_level=args.log_level,
                access_log=False, timeout_keep_alive=30)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
