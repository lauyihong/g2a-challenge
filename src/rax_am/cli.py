import argparse
import asyncio

from .assets import TASKS, fetch, repository, verify


def main():
    parser = argparse.ArgumentParser(description="RAX-AM portable research preview")
    parser.add_argument("--repo", help="Source checkout (editable installation discovers it automatically)")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "verify", "demo", "serve", "train"):
        sub = commands.add_parser(name)
        sub.add_argument("--task", choices=TASKS, default="t123")
        if name == "demo":
            sub.add_argument("--output", help="Save software smoke result JSON")
        if name == "serve":
            sub.add_argument("--port", type=int, default=8000)
        if name == "train":
            sub.add_argument("--data", required=True)
            sub.add_argument("--out", required=True)
            sub.add_argument("--dry-run", action="store_true")
            sub.add_argument("trainer_args", nargs=argparse.REMAINDER, help="Pass trainer arguments after --")
    args = parser.parse_args()
    try:
        root = repository(args.repo)
        if args.command == "fetch":
            fetch(root, args.task)
        elif args.command == "verify":
            verify(root, args.task)
        elif args.command in ("demo", "serve"):
            from .runtime import run
            asyncio.run(run(root, args.task, getattr(args, "port", 8000), args.command == "demo", getattr(args, "output", None)))
        else:
            from .training import train
            extra = args.trainer_args
            train(root, args.task, args.data, args.out, extra[1:] if extra[:1] == ["--"] else extra, args.dry_run)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"ERROR: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Stopped.\n")
