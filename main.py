"""Single entry point: `python main.py ingest | ask "question" | ui`."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import ingest
import query


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in {"ingest", "ask", "ui"}:
        print('Usage: python main.py ingest | ask "<question>" | ui')
        return 2
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "ingest":
        return ingest.main()
    if cmd == "ask":
        return query.main(rest)
    app = Path(__file__).with_name("app.py")
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)])  # noqa: S603


if __name__ == "__main__":
    sys.exit(main())
