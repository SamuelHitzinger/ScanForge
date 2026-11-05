"""Offline saved-pose evaluator; see --help. Does not run tracking or reconstruction."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scanforge_server.handheld.poses.reconstruction_eval import main


if __name__ == '__main__':
    main()
