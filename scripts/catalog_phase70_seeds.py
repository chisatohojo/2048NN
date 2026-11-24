"""Catalog recorded seed evidence, without unpickling models or creating game seeds."""

import io
import json
import zipfile

import numpy as np

from scripts.phase70_support import ROOT, budget, paths, write_json


def main():
    groups = {}
    counts = {
        "text_files": 0,
        "npz_metadata": 0,
        "zip_json_metadata": 0,
        "opaque_binary_files": 0,
        "metadata_failures": [],
    }

    def add(source, key, values):
        if source.suffix == ".data":
            family = source.parent.as_posix() + "/*.data"
        elif source.suffix == ".npz":
            family = source.parent.as_posix() + "/*.npz#metadata"
        else:
            family = source.as_posix()
        entry = groups.setdefault((family, key), {"values": set(), "sources": set()})
        entry["values"].update(v for v in values if type(v) is int)
        entry["sources"].add(source.as_posix())

    def walk(value, source, key=""):
        if isinstance(value, dict):
            for name, child in value.items():
                location = key + "." + name if key else name
                if "seed" in name.lower():
                    if type(child) is int:
                        add(source, location, [child])
                    elif isinstance(child, list) and all(type(v) is int for v in child):
                        add(source, location, child)
                if isinstance(child, (dict, list)):
                    walk(child, source, location)
        elif isinstance(value, list):
            for child in value:
                if isinstance(child, (dict, list)):
                    walk(child, source, key + "[]")

    for n, p in enumerate(paths()):
        try:
            if p.suffix in {".json", ".data"}:
                walk(json.loads(p.read_bytes()), p)
                counts["text_files"] += 1
            elif p.suffix == ".jsonl":
                with p.open(encoding="utf-8") as h:
                    for line in h:
                        if line.strip():
                            walk(json.loads(line), p)
                counts["text_files"] += 1
            elif p.suffix in {".npz", ".zip"}:
                found = False
                with zipfile.ZipFile(p) as archive:
                    for name in archive.namelist():
                        if name == "metadata.npy":
                            metadata = np.lib.format.read_array(
                                io.BytesIO(archive.read(name)), allow_pickle=False
                            )
                            walk(json.loads(str(metadata)), p)
                            counts["npz_metadata"] += 1
                            found = True
                        elif name in ("data", "metadata.json", "config.json"):
                            walk(json.loads(archive.read(name)), p)
                            counts["zip_json_metadata"] += 1
                            found = True
                if not found:
                    counts["opaque_binary_files"] += 1
            elif p.suffix in {".pth", ".pt", ".pkl", ".npy", ".ckpt"}:
                counts["opaque_binary_files"] += 1
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            counts["metadata_failures"].append({"path": p.as_posix(), "error": type(exc).__name__})
        if n % 10000 == 0:
            budget()
            print(f"catalog files={n}", flush=True)

    entries = []
    for (family, key), entry in sorted(groups.items()):
        values = sorted(entry["values"])
        if not values:
            continue
        intervals = []
        start = previous = values[0]
        for value in values[1:]:
            if value != previous + 1:
                intervals.append([start, previous])
                start = value
            previous = value
        intervals.append([start, previous])
        role = "unspecified"
        text = (family + " " + key).lower()
        for candidate in ("bootstrap", "validation", "technical", "train", "eval", "test"):
            if candidate in text:
                role = candidate
                break
        entries.append(
            {
                "source_family": family,
                "key": key,
                "role_hint": role,
                "unique_values": len(values),
                "exact_recorded_intervals_inclusive": intervals,
                "source_count": len(entry["sources"]),
                "first_source": min(entry["sources"]),
                "last_source": max(entry["sources"]),
                "meaning": "recorded value set; seed_start is an anchor, not expanded range",
            }
        )
    write_json(
        ROOT / "legacy-seed-ledger.json",
        {
            "baseline": "f459cda3d69567399f20ea5fb36298972abe8e36",
            "counts": counts,
            "entries": entries,
            "scope": "Recorded integer seed fields in configs/logs/data and safe "
            "JSON/NPZ metadata; "
            "no pickle execution; no new seeds/games; intervals compress exact recorded values.",
            "limits": "role_hint is path-based, not proof of an independent split. "
            "Anchors, derived "
            "stream offsets and unrecorded episode seeds require their original plans/source. "
            "Opaque model binaries are preserved by the hash manifest, not decoded.",
        },
    )
    print(f"seed entries={len(entries)}")


if __name__ == "__main__":
    main()
