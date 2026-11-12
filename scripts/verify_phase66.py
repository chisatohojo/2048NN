"""Verify saved labels, replay selected teacher games and audit evaluation records."""

import hashlib
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase66.kernel import collect_teacher, student_values  # noqa: E402
from learning_2048_phase66.student import Student, load_model  # noqa: E402

ROOT = Path("runs/phase66-main")
PLAN = Path("configs/phase66-plan.json")
OUT = Path("artifacts/phase66/verification.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    p = json.loads(PLAN.read_text(encoding="utf-8"))
    rows = [json.loads(s) for s in (ROOT / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    events = {r["id"]: r for r in rows}
    if len(events) != len(rows):
        raise ValueError("Duplicate events")
    labels = 0
    replay_count = 0
    student_checks = 0
    student_mismatch = 0
    for i in range(5):
        source = p["teachers"][str(i)]
        if sha(source["path"]) != source["sha256"]:
            raise ValueError("Teacher file changed")
        teacher, _ = load_checkpoint(source["path"])
        for split in ("train", "validation"):
            count = p["data"][f"{split}_games_per_model"]
            for j in range(count):
                event = events.get(f"data/{i}/{split}/{j}")
                if event is None:
                    continue
                path = Path(event["path"])
                if sha(path) != event["sha256"]:
                    raise ValueError("Immutable trace hash mismatch")
                with np.load(path, allow_pickle=False) as f:
                    meta = json.loads(str(f["metadata"]))
                    boards = f["boards"]
                    actions = f["actions"]
                    legal = f["mask"]
                    if (
                        meta["model"] != i
                        or meta["split"] != split
                        or meta["seed"] != event["seed"]
                        or meta["teacher_sha256"] != source["sha256"]
                    ):
                        raise ValueError("Trace metadata mismatch")
                    if len(boards) != event["steps"] or not np.all(
                        legal[np.arange(len(actions)), actions]
                    ):
                        raise ValueError("Trace legality mismatch")
                    if j == 0:
                        cap = 4000
                        seed = meta["seed"]
                        chance = np.random.default_rng(seed).random((cap + 2, 2))
                        ties = np.random.default_rng(seed + 2**40).random(cap)
                        replay = collect_teacher(teacher, chance, ties)
                        for key, index in (
                            ("boards", 0),
                            ("afterstates", 1),
                            ("mask", 2),
                            ("merge", 3),
                            ("bonus", 4),
                            ("teacher_values", 5),
                            ("paid", 6),
                            ("actions", 7),
                        ):
                            if not np.array_equal(f[key], replay[index]):
                                raise ValueError(f"Teacher trace replay differs: {key}")
                        replay_count += 1
                    labels += len(actions)
        final = ROOT / "students" / f"model-{i}" / "student.npz"
        student_event = events.get(f"student/{i}")
        if student_event is None:
            continue
        if sha(final) != student_event["sha256"]:
            raise ValueError("Student hash mismatch")
        params, meta = load_model(final)
        if (
            meta["model_index"] != i
            or meta["teacher_sha256"] != source["sha256"]
            or meta["plan_sha256"] != sha(PLAN)
        ):
            raise ValueError("Student provenance mismatch")
        model = Student()
        with torch.no_grad():
            for j, layer in enumerate((0, 2, 4)):
                model.layers[layer].weight.copy_(torch.from_numpy(params[j * 2]))
                model.layers[layer].bias.copy_(torch.from_numpy(params[j * 2 + 1]))
        event = events.get(f"data/{i}/validation/0")
        if event:
            with np.load(event["path"], allow_pickle=False) as f:
                boards = f["boards"]
                paid = f["paid"]
                masks = f["mask"]
                n = min(len(boards), 1000)
                with torch.no_grad():
                    q = model(
                        torch.from_numpy(boards[:n]),
                        torch.from_numpy(paid[:n]),
                        torch.from_numpy(masks[:n]),
                    ).numpy()
                for j in range(n):
                    nq = student_values(boards[j], bool(paid[j]), masks[j], *params)
                    if not np.allclose(nq[masks[j]], q[j, masks[j]], rtol=1e-5, atol=1e-6):
                        raise ValueError("Student numeric mismatch")
                    student_mismatch += int(np.argmax(nq) != np.argmax(q[j]))
                    student_checks += 1
    for r in rows:
        if r["phase"] == "evaluation":
            i = r["model"]
            j = r["seed"] - p["evaluation"]["seed_start"]
            c = r["condition"]
            if (
                not 0 <= i < 5
                or not 0 <= j < p["evaluation"]["games_per_model"]
                or c not in "ABC"
                or r["id"] != f"eval/{j}/{i}/{c}"
            ):
                raise ValueError("Evaluation identity mismatch")
            if (
                r["invalid_actions"] != 0
                or r["game_over"] == r["truncated"]
                or not 0 < r["steps"] <= 4000
            ):
                raise ValueError("Invalid evaluation termination")
            if c == "C" and not 0 <= r["agreement_steps"] <= r["steps"]:
                raise ValueError("Invalid agreement count")
            for tile, key in ((2048, "first2048"), (4096, "first4096"), (8192, "first8192")):
                if (r[key] > 0) != (r["max_tile"] >= tile):
                    raise ValueError("Tile milestone mismatch")
        if r["phase"] == "diagnostic":
            j = r["seed"] - p["diagnostic"]["seed_start"]
            i = r["model"]
            if (
                not 0 <= j < p["diagnostic"]["games_per_model"]
                or r["id"] != f"diagnostic/{j}/{i}"
                or r["game_over"] == r["truncated"]
                or not 0 < r["steps"] <= 8000
            ):
                raise ValueError("Diagnostic identity mismatch")
    result = {
        "total_events": len(rows),
        "teacher_traces": sum(r["phase"] == "data" for r in rows),
        "trace_label_steps": labels,
        "replayed_teacher_games": replay_count,
        "student_numeric_checks": student_checks,
        "student_argmax_mismatches": student_mismatch,
        "teacher_models_unchanged": 5,
        "evaluation_games": sum(r["phase"] == "evaluation" for r in rows),
        "diagnostic_games": sum(r["phase"] == "diagnostic" for r in rows),
        "plan_sha256": sha(PLAN),
        "journal_sha256": sha(ROOT / "events.jsonl"),
    }
    if OUT.exists():
        if json.loads(OUT.read_text(encoding="utf-8")) != result:
            raise ValueError("Previous verification differs")
    else:
        with OUT.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
