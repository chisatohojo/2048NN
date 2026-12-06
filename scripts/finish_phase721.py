"""Record the full independent evaluation report and combined research costs."""

import json
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase721_guard import BASE, ROOT, RUN, phase_seconds, research_seconds


def main():
    assert read(ROOT / "protection-before.json") == read(ROOT / "protection-after.json")
    assert read(ROOT / "phase720-before.json") == read(ROOT / "phase720-after.json")
    result = read(ROOT / "results.json")
    assert result["replays_verified"] == 2800 and result["training_games"] == 0
    assert read(ROOT / "view-audit.json")["new_games"] == 0
    assert read(ROOT / "tests.json")["tests"] == 666
    assert read(ROOT / "quality-final.json")["new_format_findings"] == 0
    for name, checksum in read(ROOT / "quality-final.json")["source_sha256"].items():
        assert sha(Path(name).read_bytes()) == checksum
    prior = read("artifacts/phase720/closure.json")
    resources = [read(p) for p in ROOT.glob("*-resources.json")]
    failures = {p.name for p in ROOT.glob("*-resources.json") if read(p)["returncode"]}
    assert failures == {"protection-before-resources.json"}
    data = {
        "baseline": BASE,
        "evaluation_games": 2800,
        "replays_verified": 2800,
        "training_games": 0,
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "artifact_bytes": bytes_used(ROOT, RUN),
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources),
        "combined_research_seconds": prior["research_seconds"] + research_seconds(),
        "combined_phase_seconds": prior["phase_seconds"] + phase_seconds(),
        "combined_artifact_bytes": prior["artifact_bytes"] + bytes_used(ROOT, RUN),
        "training_cpu_seconds": prior["training_cpu_seconds"],
        "phase720_training_games": 9000,
        "phase720_gradient_updates": 143660,
        "phase720_training_wall_seconds": prior["training_wall_seconds"],
        "phase720_research_seconds": prior["research_seconds"],
        "phase720_phase_seconds": prior["phase_seconds"],
        "phase720_artifact_bytes": prior["artifact_bytes"],
        "evaluation_cpu_seconds": list(Store(RUN / "evaluation-clock").iter_records())[-1][1][
            "cpu_ns"
        ]
        / 1e9,
        "evaluation_wall_seconds": list(Store(RUN / "evaluation-clock").iter_records())[-1][1][
            "wall_ns"
        ]
        / 1e9,
        "evaluation_peak_rss_bytes": read(ROOT / "research-evaluation-resources.json")[
            "peak_tree_rss_bytes"
        ],
        "protected_files": read(ROOT / "protection-after.json")["files"]
        + read(ROOT / "phase720-after.json")["files"],
        "tests": 666,
        "next_phase_started": False,
        "push_performed": False,
    }
    assert data["research_seconds"] < 1800 and data["phase_seconds"] < 7200
    assert data["artifact_bytes"] < 2 * 1024**3 and data["max_rss_bytes"] < 1024**3
    lines = [
        "# Phase 7.21 局所特徴型ネットワークの独立性能評価",
        "",
        f"基準 `{BASE}`。登録済み14条件×共通200 seed、2,800評価を完了。追加学習0。",
        "",
        "固定2手、局所epsilon=0、更新なし、上限12,000手。全ゲームの初期盤面一致と操作・出現・最終状態を照合した。",
        "第一世代は固定5モデルの同一seed比較であり、学習・推論CPU予算を揃えた比較ではない。",
        "",
        "| 条件 | 平均/中央値/最高得点 | 最大タイル | 512/1024/2048/4096/8192 件/分母（率） | "
        "平均手数 | 自然/打切り | 推論平均/P95 ms | 節点数 |",
        "|---|---:|---:|---|---:|---|---:|---:|",
    ]
    for name, r in result["conditions"].items():
        counts = "・".join(
            f"{r['arrivals'][str(t)]}/200 ({r['arrivals'][str(t)] / 2:.1f}%)"
            for t in (512, 1024, 2048, 4096, 8192)
        )
        lines.append(
            f"| {name} | {r['mean_score']:.2f}/{r['median_score']:.2f}/{r['best_score']} | "
            f"{r['maximum_tile']} | {counts} | {r['mean_moves']:.2f} | "
            f"{r['natural_ends']}/{r['step_caps']} | "
            f"{r['mean_inference_ms']:.4f}/{r['p95_inference_ms']:.4f} | {r['nodes']} |"
        )
    lines += [
        "",
        "到達割合は各件数÷200。全条件の割合・分布・生データはresults.jsonに保存した。",
        "",
        "## 学習時点の対応比較と不確実性",
        "",
        "主要比較は3,000−1,000。共通seedを3系統同時に20,000回bootstrapした百分位95%区間と、3独立系統単位の自由度2のt参考区間を区別する。600ゲームを600独立学習実験として扱わない。",
        "",
    ]
    lines += [
        "| 系統 | 1,000平均 | 2,000平均 | 3,000平均 | 主比較 3,000−1,000 | seed bootstrap 95% |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for lineage in "abc":
        scores = [
            result["conditions"][f"phase720-local-{lineage}-games-{n}"]["mean_score"]
            for n in (1000, 2000, 3000)
        ]
        delta = result["contrasts"]["1000-3000"]["scores"]["by_lineage"][lineage]
        lines.append(
            f"| {lineage.upper()} | "
            + " | ".join(f"{score:.2f}" for score in scores)
            + f" | {scores[2] - scores[0]:.2f} | {delta['interval_95']} |"
        )
    lines.append("")
    for key, metrics in result["contrasts"].items():
        lines += [
            f"### {key}",
            "",
            "```json",
            json.dumps(metrics, ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    lines += [
        "## 第一世代5モデルとの比較",
        "",
        "5モデルの平均得点一覧（最高モデルに置換しない）："
        + str(result["first_generation_model_mean_scores"]),
        json.dumps(result["first_generation_summary"], ensure_ascii=False),
        "対応得点差・到達差・推論比を示す。推論比は各モデル平均/P95の群内算術平均の比である。",
        "",
        "```json",
        json.dumps(result["reference"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## 高タイル・観戦",
        "",
        "2048以上の到達記録はhigh-tiles.jsonにモデル・系統・学習量・seed・初到達手・直前/到達盤面・最終得点・生存手数を保存した。0件は不可能を意味しない。希少事象の区間は件数不足の不確実性が大きい。",
        "起動：`.\\.venv\\Scripts\\python.exe -m scripts.phase721_view --port 18781`",
        "1・4・8面の共通seed比較、高タイル直前シークは保存記録だけを使用する。新規観戦ゲーム0。",
        "",
        "![学習時点別の独立得点](../artifacts/phase721/performance.png)",
        "",
        "## 費用と監査",
        "",
        "```json",
        json.dumps(data, indent=2),
        "```",
        "",
        "Phase 7.20は9,000学習・143,660更新。育成と評価の費用は上記で分離した。"
        "pytest666件、lint、変更Python書式、wheel成功。旧資産は全件SHA-256一致。",
        "事前監査の初回起動は補助コマンドの構文エラーで終了し、修正後の全照合が成功した。"
        "失敗した起動の時間・ログも保存し、累積予算をリセットしていない。",
        "",
        "## 残課題と次の候補",
        "",
        "A：3,000−1,000の改善と2,000−3,000の傾向が一貫するなら、完全checkpointから5,000までの追加育成を新規評価seedと別予算で設計する。",
        "B：改善が小さい・系統で逆転するなら、保存経験と価値推定の診断を先行し、表現・学習方式の研究を検討する。",
        "C：得点改善と引換えに推論費用が増えるなら、等推論CPU比較を別途登録する。今回の結果だけで学習限界は断定しない。",
        "3系統と希少高タイルの不確実性を踏まえ、主要比較の区間が0を含む場合はBを優先する。"
        "同条件の無条件反復・微調整は優先しない。",
        "提案のみ。追加学習・選抜・追加評価・Phase 7.22は開始せず停止した。pushなし。",
    ]
    Path("docs/phase721-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(
        ROOT / "completion-audit.json",
        {**data, "report_sha256": sha(Path("docs/phase721-report.md").read_bytes())},
    )


if __name__ == "__main__":
    main()
