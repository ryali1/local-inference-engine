import sys

from engine.cli import app

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("start")
    app()
