import hashlib
from collections import Counter
from pathlib import Path

import yaml
from pydantic import BaseModel

from eqg.datasets.schema import RecetteDataset


class LoadedDataset(BaseModel):
    dataset: RecetteDataset
    path: Path
    sha256: str

    def summary_by_type(self) -> dict[str, int]:
        return dict(Counter(case.type for case in self.dataset.cases))

    def summary_by_criticality(self) -> dict[str, int]:
        return dict(Counter(case.criticite for case in self.dataset.cases))

    def atelier_cases_count(self) -> int:
        return sum(1 for case in self.dataset.cases if case.origine == "atelier_metier")


def compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_recette_dataset(file_path: Path) -> LoadedDataset:
    if not file_path.exists():
        raise FileNotFoundError(f"Fichier de jeu de tests introuvable : {file_path}")
    raw_data = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    parsed = RecetteDataset.model_validate(raw_data)
    return LoadedDataset(
        dataset=parsed,
        path=file_path,
        sha256=compute_sha256(file_path),
    )
