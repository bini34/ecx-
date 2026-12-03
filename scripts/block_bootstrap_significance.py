"""Explicit saved-prediction M07 entry point; never deserialize legacy weights."""
import sys
from pathlib import Path

if __name__ == '__main__' and __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    if '--protocol' not in sys.argv and '--help' not in sys.argv:
        raise RuntimeError(
            'saved weights/encoder are legacy. No old-weight fallback. '
            'M07 requires an explicit frozen --protocol and a new --output directory '
            'for comparisons of saved M06 predictions; no fitting is performed.')
    from reports.validation.M07.run_analysis import main as run_saved_analysis
    run_saved_analysis()


if __name__ == '__main__':
    main()
