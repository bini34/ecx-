"""Explicit project locations. Importing this module never creates directories.

Defaults are rooted at this checkout. Explicit relative caller paths are relative
to the caller's working directory (or explicit base), never replaced by defaults.
Artifact paths must still go through M05's own non-symlink/trust validation; do
not normalize an untrusted artifact path here before passing it to that loader.
"""
from dataclasses import dataclass
import os
from pathlib import Path

PROJECT_ROOT=Path(__file__).resolve().parents[1]
MANIFEST_NAME='manifest.json'


def resolve_path(value=None,*,default=None,base=None):
    value=default if value is None else value
    if not isinstance(value,(str,os.PathLike)):
        raise TypeError('A nonempty text path or PathLike is required')
    raw=os.fspath(value)
    if not isinstance(raw,str):raise TypeError('Byte paths are unsupported')
    if not raw.strip() or '\x00' in raw:raise ValueError('An empty or NUL-containing path is invalid')
    path=Path(raw)
    if not path.is_absolute() and base is not None:path=resolve_path(base)/path
    return path.resolve()


def require_file(value=None,*,default=None,base=None):
    path=resolve_path(value,default=default,base=base)
    if path.is_dir():raise IsADirectoryError(str(path))
    if not path.is_file():raise FileNotFoundError(str(path))
    return path


@dataclass(frozen=True)
class ProjectPaths:
    root:Path=PROJECT_ROOT

    def __post_init__(self):
        object.__setattr__(self,'root',resolve_path(self.root))

    @property
    def raw(self):return self.root/'data/raw'
    @property
    def raw_workbook(self):return self.raw/'ecx_coffee_data_2021_2026.xlsx'
    @property
    def processed(self):return self.root/'data/processed'
    @property
    def legacy_cleaned(self):return self.processed/'ecx_coffee_cleaned.csv'
    @property
    def legacy_features(self):return self.processed/'ecx_coffee_features.csv'
    @property
    def versioned_datasets(self):return self.processed/'versions'
    @property
    def approved_dataset(self):return self.versioned_datasets/'ecx-d06-v1'
    @property
    def models(self):return self.root/'models'
    @property
    def legacy_models(self):return self.models/'saved'
    @property
    def model_artifacts(self):return self.models/'artifacts'
    @property
    def production_artifacts(self):return self.model_artifacts/'production'
    @property
    def artifact_versions(self):return self.production_artifacts/'versions'
    @property
    def tables(self):return self.root/'reports/tables'
    @property
    def figures(self):return self.root/'reports/figures'
    @property
    def validation(self):return self.root/'reports/validation'
    @property
    def temporary(self):return self.root/'reports/tmp'
    @property
    def images(self):return self.root/'images'
    @property
    def docs(self):return self.root/'docs'


PATHS=ProjectPaths()
