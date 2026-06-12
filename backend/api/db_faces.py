import json
from pathlib import Path
import numpy as np


class FaceDB:
    """
    Simple local DB:
    - stores multiple embeddings per student
    - recognizes by cosine similarity (nearest neighbor)
    """
    def __init__(self, db_dir: Path):
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.emb_path = self.db_dir / "embeddings.npz"
        self.meta_path = self.db_dir / "students.json"
        self._load()

    def _load(self):
        # defaults
        self.student_meta = {}
        self.embeddings = np.zeros((0, 512), dtype=np.float32)
        self.student_ids = np.array([], dtype=object)

        # students.json (handle empty/corrupt)
        if self.meta_path.exists():
            try:
                txt = self.meta_path.read_text(encoding="utf-8").strip()
                if txt:
                    self.student_meta = json.loads(txt)
            except Exception:
                self.student_meta = {}

        # embeddings.npz (handle corrupt)
        if self.emb_path.exists():
            try:
                data = np.load(self.emb_path, allow_pickle=True)
                self.embeddings = data["embeddings"].astype(np.float32)
                self.student_ids = data["student_ids"].astype(object)
            except Exception:
                self.embeddings = np.zeros((0, 512), dtype=np.float32)
                self.student_ids = np.array([], dtype=object)

    def save(self):
        self.meta_path.write_text(json.dumps(self.student_meta, indent=2), encoding="utf-8")
        np.savez_compressed(self.emb_path, embeddings=self.embeddings, student_ids=self.student_ids)

    def reset(self):
        # clear memory
        self.student_meta = {}
        self.embeddings = np.zeros((0, 512), dtype=np.float32)
        self.student_ids = np.array([], dtype=object)

        # delete files
        if self.meta_path.exists():
            self.meta_path.unlink()
        if self.emb_path.exists():
            self.emb_path.unlink()

    def upsert_student(self, student_id: str, name: str):
        self.student_meta[str(student_id)] = {"name": str(name)}
        self.save()

    def delete_student(self, student_id: str) -> int:
        """
        Delete a student label and ALL their embeddings.
        Returns the number of embeddings removed.
        """
        sid = str(student_id)

        # Remove metadata
        if sid in self.student_meta:
            del self.student_meta[sid]

        if self.student_ids.size == 0 or self.embeddings.shape[0] == 0:
            self.save()
            return 0

        mask = self.student_ids != sid
        removed = int((~mask).sum())

        self.student_ids = self.student_ids[mask]
        self.embeddings = self.embeddings[mask]

        self.save()
        return removed

    def list_students(self):
        """
        Return a list of student objects with id and name.
        """
        out = []
        for sid, meta in self.student_meta.items():
            out.append({"student_id": str(sid), "name": meta.get("name", str(sid))})
        out.sort(key=lambda x: x["student_id"])
        return out

    def add_embedding(self, student_id: str, emb: np.ndarray):
        emb = emb.astype(np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-9)

        self.embeddings = np.vstack([self.embeddings, emb.reshape(1, -1)])
        self.student_ids = np.append(self.student_ids, str(student_id))
        self.save()

    def recognize(self, emb: np.ndarray, threshold: float = 0.55):
        """
        Returns: (best_student_id, best_name, best_score)
        Score = cosine similarity [-1..1], higher is better.
        """
        if self.embeddings.shape[0] == 0:
            return None, "Unknown", 0.0

        emb = emb.astype(np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-9)

        sims = self.embeddings @ emb
        best_i = int(np.argmax(sims))
        best_score = float(sims[best_i])
        best_id = str(self.student_ids[best_i])
        best_name = self.student_meta.get(best_id, {}).get("name", best_id)

        if best_score < threshold:
            return None, "Unknown", best_score
        return best_id, best_name, best_score
