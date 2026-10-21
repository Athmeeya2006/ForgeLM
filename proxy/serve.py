"""`python -m proxy.serve`: container / service entry point (see cli.main_serve)."""

import sys

from .cli import main_serve

if __name__ == "__main__":
    sys.exit(main_serve())
