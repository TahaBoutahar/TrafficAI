"""Legacy entry point. Use `python main.py VIDEO` for the full interface."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic_vision.cli import main

if __name__ == "__main__":
    main()
