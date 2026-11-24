"""APViT visualizations. Run --help or see README.md for examples."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feature_visualization.cli import parse_args
from feature_visualization.workflow import run


def main():
    run(parse_args())


if __name__ == '__main__':
    main()
