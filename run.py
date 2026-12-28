"""Source-tree entry point, also works without installing this package."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from kvpool_advisor.cli import main
    raise SystemExit(main())
