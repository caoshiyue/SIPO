from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def graph_versions_dir(root: Path | None = None) -> Path:
    base = root or repo_root()
    return base / "cluster" / "graph_versions"


def latest_graph_pointer(root: Path | None = None) -> Path:
    return graph_versions_dir(root) / "latest_graph_path.txt"


def resolve_graph_path(graph_path: str | None = None, *, root: Path | None = None) -> Path:
    base = root or repo_root()
    if graph_path:
        return Path(graph_path).expanduser().resolve()

    pointer = latest_graph_pointer(base)
    if pointer.exists():
        text = pointer.read_text(encoding="utf-8").strip()
        if text:
            p = Path(text).expanduser()
            if p.exists():
                return p.resolve()
    return (base / "cluster" / "graph_schema.json").resolve()


def resolve_clusters_path(clusters_path: str | None = None, *, root: Path | None = None) -> Path:
    base = root or repo_root()
    if clusters_path:
        return Path(clusters_path).expanduser().resolve()
    return (base / "cluster" / "clusters.json").resolve()


def resolve_embeddings_path(embeddings_path: str | None = None, *, root: Path | None = None) -> Path:
    base = root or repo_root()
    if embeddings_path:
        return Path(embeddings_path).expanduser().resolve()
    return (base / "cluster" / "node_embeddings.npz").resolve()


def versioned_graph_path(name: str, *, root: Path | None = None) -> Path:
    base = root or repo_root()
    out_dir = graph_versions_dir(base)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in name).strip("._")
    if not safe:
        safe = "graph"
    return (out_dir / f"graph_schema__{safe}.json").resolve()


def write_latest_graph_pointer(path: Path, *, root: Path | None = None) -> Path:
    pointer = latest_graph_pointer(root or repo_root())
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(path.resolve()), encoding="utf-8")
    return pointer
