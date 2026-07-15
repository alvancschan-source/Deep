from __future__ import annotations

from task_interface import TaskInterface


def main() -> None:
    interface = TaskInterface()
    try:
        while True:
            try:
                query = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if query.casefold() in {"quit", "exit"}:
                break
            if query:
                print(f"udlc> {interface.chat(query)}")
    finally:
        interface.close()


if __name__ == "__main__":
    main()
