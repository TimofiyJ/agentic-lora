"""``python -m lorahouse.seed``: plan, enqueue or run the Adaptive Minds seed import.

Examples::

    python -m lorahouse.seed --dry-run            # print the plan (uses the DB when reachable)
    python -m lorahouse.seed                      # enqueue a seed_import job for the worker
    python -m lorahouse.seed --run                # import now, in this process
    python -m lorahouse.seed --run --no-profile --only qwen25-sql,qwen25-legal
    python -m lorahouse.seed --run --profile-owner tim --profile-owner alice
"""

import argparse
import sys

from pydantic import ValidationError
from sqlalchemy.exc import OperationalError

from lorahouse.config import get_settings
from lorahouse.db import make_engine, make_sessionmaker
from lorahouse.logging import configure_logging
from lorahouse.services import seed


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m lorahouse.seed", description="Seed the curated catalog.")
    parser.add_argument("--dataset", default=seed.DEFAULT_DATASET, help="Seed file stem under lorahouse/seed/")
    parser.add_argument("--only", default="", help="Comma-separated adapter names to import")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and exit without writing")
    parser.add_argument("--run", action="store_true", help="Import in this process instead of enqueueing a job")
    parser.add_argument("--no-profile", action="store_true", help="Do not create the local-qwen server profile")
    parser.add_argument(
        "--profile-owner", action="append", default=[], metavar="HF_USERNAME",
        help="Create the profile for this existing user instead of the curator (repeatable)",
    )  # fmt: skip
    return parser.parse_args(argv)


def _print_plan(args: argparse.Namespace, only: list[str] | None) -> None:
    data = seed.load_seed_file(seed.data_path(args.dataset))
    try:
        settings = get_settings()
        with make_sessionmaker(make_engine(settings.database_url))() as session:
            items = seed.plan(session, data, only)
        note = ""
    except (OperationalError, ValidationError) as exc:
        items = seed.plan(None, data, only)
        note = f" (no database: {type(exc).__name__}; existing rows not checked)"
    print(f"{data.hf_repo}@{data.revision} -> {data.namespace}/ as {seed.CURATOR_USERNAME}{note}")
    for item in items:
        detail = f"  {item.detail}" if item.detail else ""
        ref = f"{data.namespace}/{item.name}"
        print(f"  {item.action:<11} {item.card:<5} {ref:<48} {item.subfolder}{detail}")
    counts: dict[str, int] = {}
    for item in items:
        counts[item.action] = counts.get(item.action, 0) + 1
    full = sum(i.card == "full" for i in items)
    print(f"{len(items)} entries ({full} full cards): " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if data.server_profile and not args.no_profile:
        sp = data.server_profile
        owners = ", ".join(args.profile_owner) or seed.CURATOR_USERNAME
        print(f"server profile {sp['name']!r} for {owners}: {sp['base_model']}, max_loras {sp['max_loras']}, "
              f"max_lora_rank {sp['max_lora_rank']}, controller {sp['controller_url']}")


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Arguments (defaults to ``sys.argv``).

    Returns:
        Process exit code.
    """
    args = _parse(argv)
    only = [n.strip() for n in args.only.split(",") if n.strip()] or None
    if args.dry_run:
        _print_plan(args, only)
        return 0
    settings = get_settings()
    configure_logging(settings.log_level)
    factory = make_sessionmaker(make_engine(settings.database_url))
    with factory() as session, session.begin():
        if args.run:
            report = seed.run_import(
                session, settings, path=seed.data_path(args.dataset), only=only, with_profile=not args.no_profile,
                profile_owners=args.profile_owner or None,
            )
            print("\n".join(seed.report_lines(report)))
            print("validation runs in the worker (ingest_register jobs); start it with `python -m lorahouse.worker`")
            return 1 if report.failed else 0
        job = seed.enqueue_import(
            session, dataset=args.dataset, only=only, with_profile=not args.no_profile,
            profile_owners=args.profile_owner or None,
        )  # fmt: skip
        print(f"enqueued {seed.SEED_IMPORT} job {job.id}; the worker runs it (python -m lorahouse.worker)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
