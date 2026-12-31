from pathlib import Path
from contextlib import closing
import os
import shutil
import tempfile
import hashlib
import json
import numpy as np
import torch
from torch import nn
from sentence_transformers import SentenceTransformer
from database import SQLiteAdapter

ROOT = Path(__file__).resolve().parent
def open_database():
    """Keep the bundled seed immutable when users create sessions."""
    location = Path(os.environ.get("RESEARCH_DB", ROOT / ".runtime/research.sqlite"))
    if not location.exists():
        location.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=location.parent) as temp:
            copy = Path(temp) / "seed.sqlite"
            shutil.copyfile(ROOT / "research.sqlite", copy)
            try:
                os.link(copy, location)
            except FileExistsError:
                pass
    return SQLiteAdapter(location)


db_adapter = open_database()

resources = ROOT / "models"
model_dir = resources / "embedding_model"
model_manifest = json.loads((resources / "embedding_model_manifest.json").read_text(encoding="utf-8"))
model_id = model_manifest["model_id"]
model_revision = model_manifest["revision"]
for entry in model_manifest["files"]:
    data = (model_dir / entry["path"]).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry["sha256"] or len(data) != entry["bytes"]:
        raise ValueError(f"Model file mismatch: {entry['path']}")

torch.set_num_threads(4)
encoder = SentenceTransformer(str(model_dir.resolve()), device="cpu", local_files_only=True)

def encode_texts(texts):
    return np.asarray(encoder.encode(texts, batch_size=32, normalize_embeddings=True,
                      convert_to_numpy=True, show_progress_bar=False), dtype="<f4")

manifest = model_manifest
chunk_info = json.loads((ROOT / "chunk_fingerprint.json").read_text(encoding="utf-8"))
chunk_config = chunk_info["settings"]
chunk_hash = hashlib.sha256((ROOT / "chunks.jsonl").read_bytes()).hexdigest()
if chunk_hash != chunk_info["sha256"]:
    raise ValueError("Chunk file hash mismatch")

index_config = {
    "model_id": manifest["model_id"], "model_revision": manifest["revision"],
    "dimension": manifest["dimensions"], "chunk_config": chunk_config,
    "corpus_fingerprint": chunk_info["corpus_fingerprint"],
    "chunks_sha256": chunk_hash, "records": chunk_info["records"],
    "normalization": "L2", "metric": "cosine"
}

def index_digest(config):
    data = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()

def load_index(metadata_stream, expected):
    metadata = json.load(metadata_stream)
    digest = metadata.pop("fingerprint")
    if digest != index_digest(metadata):
        raise ValueError("Invalid index fingerprint")
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Incompatible metadata: {key}")

    with closing(db_adapter.connect()) as db:
        db.execute("PRAGMA foreign_keys = ON")
        rows = db.execute("""
            SELECT chunk_id, embedding, model_id, model_revision
            FROM chunks ORDER BY chunk_id
        """).fetchall()
    if len(rows) != expected["records"]:
        raise ValueError("Unexpected record count")
    for _, blob, name, revision in rows:
        if (name, revision) != (expected["model_id"], expected["model_revision"]):
            raise ValueError("Incompatible SQLite model metadata")
        if len(blob) != 4 * expected["dimension"]:
            raise ValueError("Incompatible vector dimension")
    return {key: np.frombuffer(blob, dtype="<f4") for key, blob, _, _ in rows}

def make_router():
    return nn.Sequential(nn.Linear(384, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 4))

def route_with_fallback(class_id, confidence):
    return "clarify" if confidence < 0.7 else routes[class_id]

routes = ["history", "research", "both", "unsupported"]
card = json.loads((ROOT / "router_model_card.json").read_bytes())
if card["classes"] != routes or card["encoder"]["revision"] != model_revision:
    raise ValueError("Incompatible router metadata")
if encoder.get_sentence_embedding_dimension() != manifest["dimensions"]:
    raise ValueError("Incompatible encoder dimensions")
if hashlib.sha256((ROOT / "router_weights.pt").read_bytes()).hexdigest() != card["artifacts"]["weights_sha256"]:
    raise ValueError("Router weights do not match the model card")

routing_labels = json.loads((ROOT / "router_classes.json").read_text(encoding="utf-8"))
if routing_labels != routes:
    raise ValueError("Unexpected class order")
routing_model = make_router()
routing_model.load_state_dict(torch.load(ROOT / "router_weights.pt", map_location="cpu", weights_only=True))
routing_model.eval()

with (ROOT / "index_fingerprint.json").open(encoding="utf-8") as file:
    research_index = load_index(file, index_config)
with (ROOT / "chunks.jsonl").open(encoding="utf-8") as file:
    research_records = [json.loads(line) for line in file]
if len(research_records) != len(research_index) or len({c["chunk_id"] for c in research_records}) != len(research_index):
    raise ValueError("Inconsistent chunk IDs")
research_matrix = np.stack([research_index[c["chunk_id"]] for c in research_records])
if not np.isfinite(research_matrix).all() or not np.allclose(np.linalg.norm(research_matrix, axis=1), 1, atol=1e-5):
    raise ValueError("Expected finite, normalized embeddings")

def visible_indices(state):
    with closing(db_adapter.connect()) as db:
        actor = db.execute("""
            SELECT u.tenant, u.role FROM users u JOIN cases c ON c.case_id = ?
            WHERE u.user_id = ? AND (u.user_id = c.owner_id OR u.role = 'admin')
        """, (state["case"], state["user"])).fetchone()
    if actor is None:
        return []
    return [i for i, c in enumerate(research_records) if not c["archived"] and
               (c["access"] == "public" or (c["access"] == "internal" and
                (c["tenant"] == actor["tenant"] or actor["role"] == "admin")))]


def research_tool(state, k=3):
    allowed = visible_indices(state)
    if not allowed:
        return []
    vector = encode_texts([state["query"]])[0]
    scores = research_matrix[allowed] @ vector
    top = np.argsort(-scores, kind="stable")[:k]
    return [research_records[allowed[i]] for i in top]
