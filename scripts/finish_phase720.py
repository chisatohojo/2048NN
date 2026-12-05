"""Audit training-only completion, preserve the future evaluation handoff and write the report."""

import subprocess
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import sha
from scripts.phase720_config import ROOT, RUN, STUDY, read, registered
from scripts.phase720_guard import BASE, phase_seconds, research_seconds


def report(plan, source, gate, results, protection, resources):
    yield "# Phase 7.20 局所特徴型ネットワークの3,000ゲーム育成"
    yield ""
    yield "**学習専用フェーズ。独立攻略性能は未測定。**"
    yield f"基準 `{BASE}`、固定学習ソース `{source}`。"
    yield "ネットワーク・学習条件・Phase 7.19の高速化実装を変更せず、新規3系統を育成した。"
    yield ""
    yield "## 固定条件と予算ゲート"
    yield ""
    yield "17固定パターン、72→16共有層、272→64→1、18,705パラメータ、FP32、tanh。"
    yield "新規Xavier一様・bias 0。Neural-1＋epsilon=0.1、1手TD、報酬÷1,024、割引1。"
    yield "Adam 0.001、Huber δ=1、バッチ128、FIFO 50,000、初期充填1,024、更新16手、同期500更新。"
    yield "12,000手上限、25ゲーム保存、2論理CPU、数値計算1スレッドを維持した。"
    yield ""
    yield "| 外挿項目 | 秒 |"
    yield "|---|---:|"
    for key, label in (
        ("training_seconds", "9,000学習 実経過"),
        ("training_cpu_seconds", "学習CPU"),
        ("diagnostics_milestones_seconds", "診断・モデル保存予約"),
        ("replay_seconds", "9,000再生予約"),
        ("technical_seconds", "今回の研究実測"),
        ("safe_stop_seconds", "安全停止予約"),
        ("research_forecast_seconds", "研究総外挿"),
        ("postflight_hash_seconds", "事後SHA予約"),
        ("final_audit_reserve_seconds", "テスト・wheel・観戦・監査予約"),
        ("phase_forecast_seconds", "Phase全体外挿"),
    ):
        yield f"| {label} | {gate[key]:,.2f} |"
    yield ""
    yield "研究1,750秒ゲート: " + (
        "**PASS**。" if gate["conditions"]["research_forecast"] else "**HOLD**。"
    )
    yield "Phase全体6,900秒ゲート: " + (
        "**PASS**。" if gate["conditions"]["phase_forecast"] else "**HOLD**。"
    )
    yield (
        f"手数成長1.25、時間費用1.10を加え、約{gate['training_moves']:,}手、"
        f"約{gate['gradient_updates_approx']:,}更新と見積もった。"
    )
    yield "短期試験の速度向上は値引きせず、Phase 7.19の新旧倍率は1を下限として採用した。"
    yield "初期準備180秒も全体経過に算入し、全件SHA照合の実測×1.4と監査予約900秒を確保した。"
    yield (
        f"成果物外挿{gate['artifact_forecast_bytes'] / 1024**2:.2f} MiB、"
        f"技術試験最大RSS {gate['peak_python_rss_bytes'] / 1024**2:.2f} MiB。"
    )
    yield ""
    if results is None:
        yield "ゲートHOLDのため正式学習を開始していない。規模・系統数・安全条件は変更しなかった。"
    else:
        yield "## 各系統の学習結果"
        yield ""
        yield "以下はepsilon-greedy学習方策の得点であり、固定Neural-2の独立性能ではない。"
        yield "全系統でモデル・ターゲット・Adam・FIFO・乱数・カウンタを継続した。"
        yield ""
        yield (
            "| 系統 | ゲーム | 平均得点 | 最大タイル | 512/1024/2048/4096到達件数 | "
            "更新/同期 | CPU秒 | 実経過秒 |"
        )
        yield "|---|---:|---:|---:|---|---|---:|---:|"
        for name, row in results["training"].items():
            archive = row["archive"]
            counts = "/".join(str(archive["arrivals"][str(t)]) for t in (512, 1024, 2048, 4096))
            yield (
                f"| {name[-1].upper()} | {row['games']:,} | {archive['mean_score']:,.2f} | "
                f"{archive['maximum_tile']:,} | {counts}（各/3,000） | "
                f"{row['updates']:,}/{row['syncs']} | "
                f"{row['cpu_seconds']:.2f} | {row['wall_seconds']:.2f} |"
            )
        yield ""
        yield "各100ゲーム区間の全記録と全ゲームCSVを保存した。代表的な推移は次のとおり。"
        yield ""
        yield "| 系統 | 1～100平均 | 901～1000平均 | 1901～2000平均 | 2901～3000平均 | 非有限値 |"
        yield "|---|---:|---:|---:|---:|---:|"
        for name, row in results["training"].items():
            values = " | ".join(f"{row['blocks'][i]['mean_score']:,.2f}" for i in (0, 9, 19, 29))
            yield f"| {name[-1].upper()} | {values} | {row['nonfinite']} |"
        yield ""
        yield "| 系統 | 学習最大RSS MiB | 保存容量 MiB | 局所W1変化L2 | 全体W2/W3変化L2 |"
        yield "|---|---:|---:|---:|---:|"
        for name, row in results["training"].items():
            norms = row["diagnostics"][-1]["local"]["parameter_l2"]
            global_change = (norms[2] ** 2 + norms[4] ** 2) ** 0.5
            yield (
                f"| {name[-1].upper()} | {row['peak_rss_bytes'] / 1024**2:.2f} | "
                f"{row['bytes'] / 1024**2:.2f} | {norms[0]:.4f} | {global_change:.4f} |"
            )
        yield ""
        yield "学習曲線はゲーム数基準と累積CPU基準をPNG・SVG・PDFで保存した。"
        yield (
            "[ゲーム数別曲線](../artifacts/phase720/growth-games.png) / "
            "[CPU別曲線](../artifacts/phase720/growth-cpu.png)"
        )
        yield "TD誤差、loss、勾配、予測/目標値、層別重み変化、FIFO経験はresults.jsonに収録した。"
        yield ""
        yield "## モデル・完全checkpoint・観戦"
        yield ""
        yield "未学習・1,000・2,000・3,000の計12モデルを保存し、全9,000学習ゲームを再生照合した。"
        yield "各系統の保存先は `runs/phase720/study/phase720-local-{a,b,c}/`。"
        yield "重みは `milestones/`、全学習状態は `checkpoints/`、時計は `clock-start/clock-end/`。"
        yield "最終checkpointは全学習状態、次のseed、3,000完了、CPU/実経過、残予算と実装IDを含む。"
        yield "最終状態を新しい学習器へ復元し、重みとFIFO経験を検証した。次の2,000 seedも予約済み。"
        yield (
            "全モデルSHA-256とcheckpoint参照は "
            "[引継ぎ記録](../artifacts/phase720/phase721-handoff.json) に保存した。"
        )
        yield ""
        yield "既存EVOLUTION ARENAの盤面・再生部品を再利用し、保存済み学習ゲームだけを観戦する。"
        yield "初期・中期・後期・最高得点・高タイルを選択でき、1・4・8面を実画面で照合した。"
        yield "観戦確認は選択肢の待機条件を修正して再試行し、保存済み13盤面が一致した。"
        yield r"起動: `.\.venv\Scripts\python.exe -m scripts.phase720_view --port 18780`"
        yield "観戦用の追加ゲームは実行していない。"
    yield ""
    yield "## 技術検証とPhase 7.21の準備"
    yield ""
    technical = read(ROOT / "technical.json")
    yield (
        f"旧CPUランナー・保存拡張版・途中再開版の各24ゲーム、計72ゲームを再生照合した。"
        f"各{technical['updates_each']}更新で、操作・出現・得点・TD・学習状態が一致した。"
    )
    yield "13ゲーム目の7手で中断し、確定済みCPU/実経過の引継ぎを確認した。正式seedとは分離した。"
    yield "登録時の依存ファイルパス誤りはゲーム開始前に修正した。失敗記録と費用も保存した。"
    yield ""
    yield "Phase 7.21は3時点×3系統＋第一世代5モデル、共通200新規seed、計2,800評価を予約した。"
    yield "固定2手、重み更新なし、12,000手上限、局所型epsilon=0。モデル・時点・seedは選び直さない。"
    yield "主要比較は同系統3,000−1,000。共通seedの95%bootstrap区間と3独立系統の参考区間を区別する。"
    yield "2048/4096件数と率、推論平均/P95は副次指標。中間差と第一世代同seed比較は参考である。"
    yield "第一世代5モデルは登録済みの同じファイルSHA-256と照合した。評価seedの履歴重複は0。"
    yield "正式独立評価は0ゲーム。独立攻略性能は未測定。Phase 7.21の実装・評価は開始していない。"
    yield ""
    yield "## 完了監査と費用"
    yield ""
    yield f"旧資産{protection['files']:,}件の事前・事後SHA-256が一致した。README全文も照合した。"
    tests = read(ROOT / "tests.json")
    yield (
        f"pytest {tests['tests']}件（基準661＋追加5）、欠落・重複・skipなし。"
        f"旧99面アリーナ14件は{len(tests['legacy_timed_attempts'])}試行で成功。"
    )
    yield "ruff lint、変更ファイルの書式、wheel成功。既存の書式指摘67件を増やしていない。"
    yield (
        f"研究累積{resources['research_seconds']:.2f}秒、Phase全体{resources['phase_seconds']:.2f}秒、"
        f"Pythonツリー最大RSS {resources['max_tree_rss_bytes'] / 1024**2:.2f} MiB、"
        f"新規成果物{resources['artifact_bytes'] / 1024**2:.2f} MiB。"
    )
    yield "各段階の実経過・RSS・CPU制限はresources記録、最終費用はclosure.jsonへ保存する。"
    yield "残課題は固定Neural-2の独立評価と予算審査。学習中の得点から攻略性能向上は断定しない。"
    yield "完了後は停止する。追加学習・独立評価・設定変更・次Phaseへは進まず、GitHubへpushしない。"
    yield ""
    yield (
        "[事前登録](phase720-protocol.md) / "
        "[計算ゲート](../artifacts/phase720/budget-gate.json) / "
        "[完了監査](../artifacts/phase720/completion-audit.json)"
    )


def main():
    plan, source = registered()
    before, after = read(ROOT / "protection-before.json"), read(ROOT / "protection-after.json")
    assert before == after and after["unchanged"]
    gate = read(ROOT / "budget-gate.json")
    results = read(ROOT / "results.json") if gate["passed"] else None
    if results:
        assert results["formal_training_games"] == results["replays_verified"] == 9000
        assert results["independent_evaluation_games"] == 0
        handoff = read(ROOT / "phase721-handoff.json")
        assert len(handoff["local_models"]) == 9 and len(handoff["all_twelve_models"]) == 12
        assert (
            handoff["evaluation_seeds_sha256"]
            == read(ROOT / "seed-audit.json")["evaluation_seeds_sha256"]
        )
        assert read(ROOT / "view-audit.json")["new_games_played"] == 0
        assert read(ROOT / "complete-checkpoint-audit.json")["all_state_bitwise"]
        assert not (STUDY / "evaluation").exists()
    else:
        assert not STUDY.exists()
    assert read(ROOT / "tests.json")["tests"] == 666
    assert read(ROOT / "quality.json")["new_format_findings"] == 0
    for path, expected in read(ROOT / "closing-quality-final.json")["source_sha256"].items():
        assert sha(Path(path).read_bytes()) == expected, path
    old = subprocess.check_output(["git", "diff", "--name-only", "--diff-filter=CDMRTUXB", BASE])
    assert not old.strip()
    resources = [read(p) for p in ROOT.glob("*-resources.json")]
    failures = [p.name for p in ROOT.glob("*-resources.json") if read(p)["returncode"]]
    assert set(failures) == {
        "seed-audit-resources.json",
        "research-technical-resources.json",
        "view-resources.json",
    }
    total = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "artifact_bytes": bytes_used(ROOT, RUN),
        "max_tree_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources),
    }
    assert total["research_seconds"] < 1800 and total["phase_seconds"] < 7200
    assert total["artifact_bytes"] < 2 * 1024**3 and total["max_tree_rss_bytes"] < 1024**3
    with Path("docs/phase720-report.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(report(plan, source, gate, results, after, total)) + "\n")
    write_json(
        ROOT / "completion-audit.json",
        {
            "baseline": BASE,
            "source": source,
            "gate_passed": gate["passed"],
            "formal_training_games": 9000 if results else 0,
            "formal_evaluation_games": 0,
            "technical_games": 72,
            "replays_verified": 9000 if results else 0,
            "milestone_models": 12 if results else 0,
            "complete_final_checkpoints": 3 if results else 0,
            "phase721_started": False,
            "protected_files": after["files"],
            "tests": 666,
            "recorded_setup_failures": failures,
            **total,
            "report_sha256": sha(Path("docs/phase720-report.md").read_bytes()),
            "push_permitted": False,
            "stop_after_phase": True,
        },
    )


if __name__ == "__main__":
    main()
