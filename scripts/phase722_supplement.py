"""Complete milestone buffer/batch and global-head diagnostics on frozen records."""

import zlib

import numpy as np

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.local_fast import first_layer
from learning_2048.afterstate.local_value import PATTERNS, unpack
from learning_2048.afterstate.training import Replay
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store
from scripts.phase712_replay import replay
from scripts.phase720_config import read, specs
from scripts.phase721_study import verify
from scripts.phase722_guard import ROOT
from scripts.phase722_study import counts, guard, stat, summary


def main():
    plan = read("configs/phase720-plan.json")
    stages = {}
    for spec in specs(plan):
        name = spec["id"]
        ring = Replay(plan["capacity"])
        rng = np.random.default_rng(spec["sampling_seed"])
        total = steps = updates = 0
        h = np.zeros((3, 18), np.int64)
        p = np.zeros((17, 18**4), np.uint32)
        for _, cp in Store(f"runs/phase720/study/{name}/checkpoints").iter_records():
            for item in cp["games"]:
                pre, after, _, _, _ = replay(item["game"], 12000)
                for a, post in zip(after, pre[1:], strict=True):
                    ring.append(a, post)
                    steps += 1
                    if steps % 16 == 0 and ring.size >= 1024:
                        counts(ring.sample(rng, 128)[:, 0], h, p)
                        updates += 1
                total += 1
            assert rng.bit_generator.state == cp["learner"]["sampling_rng"]
            saved = np.frombuffer(
                zlib.decompress(unbinary(cp["learner"]["replay"]["boards"])), np.int8
            ).reshape(-1, 2, 16)
            assert np.array_equal(saved, ring.data[: ring.size])
            if total % 1000 == 0:
                bh = np.zeros((3, 18), np.int64)
                bp = np.zeros((17, 18**4), np.uint32)
                counts(ring.data[: ring.size, 0], bh, bp)
                stages[f"{name}/{total}"] = {
                    "batch": summary(h, p),
                    "buffer": summary(bh, bp),
                    "updates_in_block": updates,
                }
                h.fill(0)
                p.fill(0)
                updates = 0
            guard()
        print(f"{name}: milestone batches and buffers exact", flush=True)
    write_json(ROOT / "stage-experience.json", stages)
    after = np.array([r["after"] for r in read(ROOT / "samples.json")["boards"]], np.int8)
    representations = {}
    for model in verify()["all_twelve_models"]:
        params = unpack(unbinary(read(model["path"])["weights"]))
        local = np.tanh(first_layer(after, params[0], params[1]))
        head = np.tanh(local.reshape(-1, 272) @ params[2] + params[3])
        flat = local.reshape(-1, 16)
        d = np.linalg.norm(flat[1:] - flat[:-1], axis=1)
        examples = []
        for i in np.argsort(d):
            a = after[i // 17, PATTERNS[i % 17]]
            b = after[(i + 1) // 17, PATTERNS[(i + 1) % 17]]
            if np.array_equal(a, b):
                continue
            examples.append(
                {
                    "distance": float(d[i]),
                    "pattern_a": a.tolist(),
                    "pattern_b": b.tolist(),
                    "sample_indices": [int(i // 17), int((i + 1) // 17)],
                }
            )
            if len(examples) == 5:
                break
        representations[model["id"]] = {
            "global_tanh64": stat(head),
            "global_saturation_abs_gt_099": float(np.mean(abs(head) > 0.99)),
            "closest_nonidentical_adjacent_examples": examples,
            "search_population": "adjacent sample-pattern rows only; not global nearest neighbors",
        }
    write_json(ROOT / "global-representation.json", representations)


if __name__ == "__main__":
    main()
