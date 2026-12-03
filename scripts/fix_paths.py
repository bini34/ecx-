"""
Fix absolute file:/// links -> relative paths, remove 'production-grade' and 'democratizes'
in thesis and documentation files.
Run from repo root: python scripts/fix_paths.py
"""
import re
import pathlib
import sys

if __name__ == '__main__' and __package__ in (None,''):
    sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from src.paths import PATHS,require_file

DOCS = [
    (PATHS.root/'docs/Final_Project_Report_Master_Thesis.md'),
    (PATHS.root/'docs/Implementation_and_Testing_Report.md'),
    (PATHS.root/'docs/Software_Requirements_Specification_SRS.md'),
    (PATHS.root/'docs/System_Design_Specification_SDD_ODD.md'),
    (PATHS.root/'docs/User_Manual.md'),
]

# Pattern: file:///c:/Users/PC/.../foo/bar -> foo/bar
ABS_URL_PATTERN = re.compile(
    r'file:///c:/Users/PC/Downloads/'
    r'Machine%20Learning-Based%20Coffee%20Price%20Prediction%20and%20Trading%20Simulation%20Platform%20for%20ECX/'
    r'([^\)\"\s]+)',
    re.IGNORECASE,
)

def fix_document_paths(paths=None):
    for item in DOCS if paths is None else paths:
        fpath=(PATHS.root/item) if paths is None else require_file(item)
        if not fpath.exists():
            print(f'  SKIP (not found): {fpath}')
            continue
        text = fpath.read_text(encoding='utf-8')
        # Replace absolute links
        new_text = ABS_URL_PATTERN.sub(lambda m: m.group(1).replace('%20', ' '), text)
        # Remove 'production-grade'
        new_text = re.sub(r'production-grade\s*', '', new_text, flags=re.IGNORECASE)
        # Remove 'democratizes' / 'democratize'
        new_text = re.sub(r'democratiz(?:es?|ing)\s+', '', new_text, flags=re.IGNORECASE)
        if new_text != text:
            fpath.write_text(new_text, encoding='utf-8')
            print(f'  Updated: {fpath}')
        else:
            print(f'  Unchanged: {fpath}')

    print('Done.')


if __name__ == '__main__':
    fix_document_paths()
