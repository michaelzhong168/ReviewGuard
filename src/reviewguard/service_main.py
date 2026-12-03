"""Commands to migrate, serve, dispatch and execute service tasks."""

import argparse
from time import sleep

import psycopg
import uvicorn
from kombu.exceptions import OperationalError

from reviewguard.bootstrap import build_service
from reviewguard.config.service import ServiceSettings


def main() -> None:
    """Run one service process using configuration from the environment."""
    parser = argparse.ArgumentParser(prog="reviewguard-service")
    parser.add_argument("command", choices=("migrate", "serve", "dispatch", "worker"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()
    try:
        settings = ServiceSettings.from_env()
    except ValueError as error:
        parser.error(str(error))
    service = build_service(settings)
    match args.command:
        case "migrate":
            try:
                service.migrate()
            except psycopg.Error:
                parser.exit(1, "ReviewGuard database migration failed\n")
        case "serve":
            uvicorn.run(service.api, host=args.host, port=args.port, access_log=False)
        case "dispatch":
            while True:
                try:
                    if service.dispatch_one():
                        continue
                except (OperationalError, psycopg.Error):
                    print("ReviewGuard dispatch unavailable", flush=True)
                sleep(2)
        case "worker":
            service.celery.worker_main(
                [
                    "worker",
                    "--loglevel=WARNING",
                    f"--concurrency={args.concurrency}",
                ]
            )


if __name__ == "__main__":
    main()
