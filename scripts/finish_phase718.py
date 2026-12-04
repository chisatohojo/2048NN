"""Seal the technical-only result when the fixed scale forecast is HOLD."""

import subprocess
import time
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase710_config import require
from scripts.phase716_config import read
from scripts.phase718_guard import BASE, ROOT, RUN, spent
from scripts.phase718_study import registered

MIB = 1024**2


def report(result, tests, quality, protection, resources):
    proof = result["compatibility"]
    yield "# Phase 7.18 局所特徴型Neural Afterstate Value Networkの学習規模拡張"
    yield ""
    yield "**固定予算ゲートはHOLD。技術検証を完了した。**"
    yield f"基準 `{BASE}`、事前登録ソース `{result['source']}`。"
    yield ""
    yield "## 計算予算ゲート"
    yield ""
    yield "| 項目 | 外挿・実測 秒 |"
    yield "|---|---:|"
    for field, name in (
        ("training_seconds", "局所型15,000ゲーム学習 外挿"),
        ("local_evaluation_seconds", "局所型1,800ゲーム評価 外挿"),
        ("first_generation_seconds", "第一世代1,000ゲーム評価 既存実測"),
        ("technical_seconds", "技術処理 実測"),
        ("reserve_seconds", "安全停止の予約"),
        ("forecast_seconds", "**研究外挿の合計**"),
    ):
        yield f"| {name} | {result[field]:,.2f} |"
    yield ""
    limit = 1750
    exceed = result["forecast_seconds"] - limit
    yield f"固定境界{limit:,}秒を{exceed:.2f}秒超過した。"
    yield (
        f"学習はPhase 7.17の局所型{result['source_training_games']:,}ゲーム、"
        f"CPU {result['source_training_cpu_seconds']:.3f}秒、"
        f"実経過{result['source_training_wall_seconds']:.2f}秒を基にした。"
    )
    yield (
        f"6系統の終盤の完全区間は平均{result['late_training_mean_moves']:.2f}手/ゲーム。"
        f"15,000ゲームでは約{result['training_moves']:,}手、"
        f"勾配更新約{result['training_updates_approx']:,}回、"
        f"学習CPU約{result['training_cpu_seconds']:.2f}秒と見積もった。"
    )
    yield "第一世代の参照はPhase 7.11の保存済み実測。5モデルのSHA-256を固定対照と照合した。"
    yield "新規seedによる第一世代との得点比較は未実施。"
    yield (
        f"Phase外挿{result['whole_phase_forecast_seconds']:.2f}秒、"
        f"容量外挿{result['forecast_artifact_bytes'] / MIB:.2f} MiBも記録した。"
    )
    if not result["conditions"]["phase_forecast"]:
        yield "事後照合の予約込みのPhase外挿も、事前登録した6,900秒の開始基準を超えた。"
    yield ""
    yield "## 技術検証"
    yield ""
    yield "Phase 7.17の固定ゲーム数ランナーで、従来の局所型実装をそのまま使用した。"
    yield "17固定パターン、18,705パラメータ、Neural-1＋εと1手TDの構成を維持した。"
    yield (
        f"旧版・無中断・途中再開の各24ゲームを比較し、{proof['games_verified']}ゲームを再生照合。"
        f"各走行の{proof['updates_each']}回の勾配更新、操作・出現・得点・乱数、"
        "オンライン・ターゲット重み、Adam、リプレイFIFOが一致した。"
    )
    yield "第13ゲームの7手で中断し、学習CPU時間と実経過時間の引継ぎを確認した。"
    for name, key in (("無中断", "clock_continuous"), ("途中再開", "clock_resumed")):
        clock = proof[key]
        yield (
            f"{name}のCPUは{clock['cpu_ns'] / 1e9:.4f}秒、実経過は{clock['wall_ns'] / 1e9:.4f}秒。"
        )
    yield ""
    yield "## 保留した評価と次の研究"
    yield ""
    yield "正式学習・独立評価は各0ゲーム。1,000・3,000・5,000ゲーム時点は未測定。"
    yield "成長曲線、対応得点差、2048・4096以上到達率、同一seedの第一世代比較は未評価。"
    yield "観戦はPhase 7.17の既存記録を利用できる。"
    yield r"`.\.venv\Scripts\python.exe -m scripts.phase717_view --port 18770`"
    yield "次は固定規模を再試行する前に、同じ方策と更新を保つ学習・推論の高速化を検証する。"
    yield "高速化後の実測で全14条件と安全停止の予備を含む総外挿を再計算する。"
    yield ""
    yield "## 最終監査"
    yield ""
    yield f"旧資産{protection['files']:,}件のSHA-256は事前・事後で一致した。"
    timed = tests["legacy_timed_attempts"]
    yield f"pytest {tests['tests']}件。旧99面アリーナ時限14件は{len(timed)}試行で成功。"
    yield "ruff lint、変更箇所の書式、wheel成功。"
    yield f"既存書式指摘{quality['legacy_format_findings']}件を維持した。"
    yield (
        f"研究{resources['research_seconds']:.2f}秒、Phase全体{resources['phase_seconds']:.2f}秒。"
        f"技術のPython最大RSS {result['technical_peak_python_rss_bytes'] / MIB:.2f} MiB、"
        f"新規成果物{resources['artifact_bytes'] / MIB:.2f} MiB。"
    )
    yield ""
    yield "[事前登録](phase718-protocol.md)"
    yield "[予算ゲート](../artifacts/phase718/technical-gate.json)"
    yield "[完了監査](../artifacts/phase718/completion-audit.json)"


def main():
    _, source = registered()
    result, before, after, tests, quality = (
        read(ROOT / f"{name}.json")
        for name in ("technical-gate", "protection-before", "protection-after", "tests", "quality")
    )
    require(result["source"] == source and not result["passed"], "Not a technical-only outcome")
    require(not result["conditions"]["research_forecast"], "Unexpected gate reason")
    require(result["compatibility"]["games_verified"] == 72, "Technical replay proof differs")
    require(not (RUN / "study").exists(), "Unexpected formal data")
    require(before == after and after["unchanged"], "Historical assets differ")
    require(tests["tests"] == 653 and tests["collected_nodeids_exact_match"], "Test audit differs")
    require(quality["lint"] and quality["new_format_findings"] == 0, "Quality audit differs")
    args = ["git", "diff", "--name-only", "--diff-filter=CDMRTUXB", BASE]
    require(not subprocess.check_output(args).strip(), "Old tracked assets differ")
    r = [read(p) for p in ROOT.glob("*-resources.json")]
    require(all(x["returncode"] == 0 for x in r), "Resource runner failure")
    resources = {
        "research_seconds": spent(),
        "phase_seconds": time.time() - read(ROOT / "session.json")["start_epoch"],
        "artifact_bytes": bytes_used(ROOT, RUN),
        "max_tree_rss_bytes": max(x["peak_tree_rss_bytes"] for x in r),
    }
    require(
        resources["research_seconds"] < 1800
        and resources["phase_seconds"] < 7200
        and resources["artifact_bytes"] < 2 * 1024**3
        and resources["max_tree_rss_bytes"] < 1024**3,
        "Resource limit exceeded",
    )
    with Path("docs/phase718-report.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(report(result, tests, quality, after, resources)) + "\n")
    write_json(
        ROOT / "completion-audit.json",
        {
            "decision": "technical-only",
            "baseline": BASE,
            "source": source,
            "formal_training_games": 0,
            "formal_evaluation_games": 0,
            "technical_games": 72,
            "protected_files": after["files"],
            "tests": tests["tests"],
            "legacy_attempts": tests["legacy_timed_attempts"],
            **resources,
        },
    )


if __name__ == "__main__":
    main()
