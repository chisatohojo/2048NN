"""Immutable checkpoint records; unresolved partial writes halt recovery."""

import hashlib
import json
import os
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def write_exclusive(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if path.read_bytes() != data:
        raise OSError(f"Readback differs: {path}")


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, index, sequence, state):
        prefix = f"{index:05d}-{sequence:05d}"
        payload = encode(state)
        data = self.root / f"{prefix}.data"
        ref = self.root / f"{prefix}.commit"
        write_exclusive(data, payload)
        record = {"data": data.name, "sha256": sha(payload), "index": index,
                  "sequence": sequence, "id": state["id"]}
        write_exclusive(ref, encode(record))
        return record

    def iter_records(self):
        data_files = {p.stem: p for p in self.root.glob("*.data")}
        refs = {p.stem: p for p in self.root.glob("*.commit")}
        if set(data_files) != set(refs):
            raise RuntimeError("Uncommitted or missing checkpoint; preserve and inspect")
        for stem in sorted(refs):
            try:
                ref = json.loads(refs[stem].read_bytes())
                payload = data_files[stem].read_bytes()
                state = json.loads(payload)
            except (ValueError, OSError) as e:
                raise RuntimeError("Malformed checkpoint; preserve and inspect") from e
            if (ref["data"] != data_files[stem].name or ref["sha256"] != sha(payload)
                    or ref["id"] != state["id"]
                    or stem != f"{ref['index']:05d}-{ref['sequence']:05d}"):
                raise RuntimeError("Checkpoint hash, ID or sequence mismatch")
            yield ref, state

    def load(self):
        return list(self.iter_records())
