"""Train, save and load the model bundle the service serves.

A bundle holds the fitted V1 hybrid model, the frozen catalog and training
histories, and metadata about the run. It is written as a pickle next to a
JSON manifest with its SHA-256, and loading refuses a file whose hash does
not match. Pickles can run code when loaded, so only load bundles built here.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from data.demo import make_demo
from data.load import load_retailrocket, split_time
from models.common import ModelData, rank
from models.v1_baseline import Baseline

BUNDLE_FILE = "model.pkl"
MANIFEST_FILE = "manifest.json"
FORMAT_VERSION = 1


@dataclass
class ModelBundle:
    model: Baseline
    metadata: dict = field(default_factory=dict)

    @property
    def data(self) -> ModelData:
        return self.model.data

    def item_info(self, index: int) -> dict:
        row = self.data.catalog.iloc[index]
        name = row.get("name", "")
        return {
            "item_id": self.data.items[index],
            "name": "" if pd.isna(name) else str(name),
            "category": self.data.categories[index],
        }

    def recommend(self, user_id: str, k: int) -> tuple[bool, list[tuple[int, float]]]:
        """Top-k unseen items. Users without history get the popularity fallback."""

        scores = self.model.score(user_id)
        seen = self.data.seen.get(user_id, set())
        ranked = rank(scores, seen, k)
        return user_id in self.data.user_index, [(int(i), float(scores[i])) for i in ranked]

    def similar(self, item_id: str, k: int) -> tuple[str, list[tuple[int, float]]]:
        """Items like ``item_id``: latent-factor cosine plus co-visits, or same category."""

        data = self.data
        index = data.item_index[item_id]
        factors = self.model.item_factors
        norms = np.linalg.norm(factors, axis=1)
        co_visit = np.zeros(len(data.items))
        for other, count in self.model.neighbors.get(index, {}).items():
            co_visit[other] = count
        if norms[index] > 0 or co_visit.any():
            safe = np.where(norms > 0, norms, 1.0)
            cosine = factors @ factors[index] / (safe * max(norms[index], 1e-12))
            cosine = np.clip(cosine, 0, None) * (norms > 0)
            if co_visit.max() > 0:
                co_visit /= co_visit.max()
            scores = 0.5 * cosine + 0.5 * co_visit
            strategy = "collaborative"
        else:
            same = data.item_categories == data.item_categories[index]
            scores = same * (0.5 + 0.5 * data.popularity)
            strategy = "category_fallback"
        ranked = rank(scores, {index}, k)
        return strategy, [(int(i), float(scores[i])) for i in ranked if scores[i] > 0]


def load_events(source: str, path: str = "", max_events: int | None = None):
    if source == "demo":
        return make_demo()
    if source == "retailrocket":
        return load_retailrocket(path, max_events)
    raise ValueError(f"Unknown source {source!r}; use 'demo' or 'retailrocket'")


def build_bundle(events: pd.DataFrame, catalog: pd.DataFrame, source: str) -> ModelBundle:
    """Fit V1 on the training slice of the same time split the offline evaluation uses."""

    train, _, _ = split_time(events)
    extra = pd.DataFrame({"item_id": train["item_id"].unique(), "name": "", "category": ""})
    catalog = pd.concat([catalog, extra]).drop_duplicates("item_id")
    data = ModelData(train, catalog)
    model = Baseline().fit(data)
    metadata = {
        "format_version": FORMAT_VERSION,
        "model": model.name,
        "source": source,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "train_events": len(train),
        "train_cutoff": train["timestamp"].max().isoformat(),
        "users": len(data.users),
        "items": len(data.items),
    }
    return ModelBundle(model, metadata)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_bundle(bundle: ModelBundle, directory: str | Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / BUNDLE_FILE
    with target.open("wb") as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
    manifest = {**bundle.metadata, "file": BUNDLE_FILE, "sha256": _sha256(target)}
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return target


def load_bundle(directory: str | Path) -> ModelBundle:
    directory = Path(directory)
    manifest_path = directory / MANIFEST_FILE
    if not manifest_path.exists():
        raise FileNotFoundError(f"No {MANIFEST_FILE} in {directory}; build a bundle first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported bundle format {manifest.get('format_version')}")
    target = directory / manifest["file"]
    if _sha256(target) != manifest["sha256"]:
        raise ValueError(f"Checksum mismatch for {target}; refusing to load")
    with target.open("rb") as handle:
        bundle = pickle.load(handle)
    if not isinstance(bundle, ModelBundle):
        raise TypeError("File does not contain a ModelBundle")
    return bundle
