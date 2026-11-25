"""APViT visualizations. Run --help or see README.md for examples."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feature_visualization.cli import parse_args


def main():
    args = parse_args()
    if args.mode == 'mean_features':
        from feature_visualization.mean_maps import create_means
        create_means(args)
    else:
        from feature_visualization.workflow import run
        run(args)


if __name__ == '__main__':
    main()
