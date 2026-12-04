"""Generate the Phase 7.17 report and completion seal from verified evidence."""

import re
import subprocess
import time
from pathlib import Path
from statistics import mean

from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase710_config import require
from scripts.phase717_config import ROOT, RUN, read, registered
from scripts.phase717_guard import BASE, spent
from scripts.phase717_learning import SECOND

MIB = 1024**2


def interval(bounds, factor=1):
    a, b = (factor * v for v in bounds)
    return f"［{a:+,.2f}, {b:+,.2f}］"


def effect(row, factor=1):
    return f"{factor * row['mean_difference']:+,.2f} {interval(row['interval_95'], factor)}"


def line(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def groups(data):
    for a, b in data["pairs"]:
        yield data["evaluation"][a], data["evaluation"][b]


def formal(data):
    result = data["comparison"]["score"]
    score = result["paired_shared_seed"]
    lower, _ = result["independent_six_pairs_t95"]
    yield "## 正式評価"
    yield ""
    fit, evaluation = data["training"], data["evaluation"]
    games = data["verified"]["training_games"]
    yield f"6組12モデルの学習{games:,}ゲームと独立評価2,400ゲームを実施した。"
    yield "保存操作、出現、得点、最大タイル、終了状態、乱数と共通初期盤面を照合した。"
    yield "独立評価は全モデルで固定Neural-2、ε=0。評価中は重みを凍結した。"
    yield ""
    yield line("組", "A平均", "B平均", "B−A・共通seed 95%", "2048以上 A→B", "4096以上 A→B")
    yield line("---", "---:", "---:", "---:", "---:", "---:")
    for i, ((a, b), changed) in enumerate(zip(groups(data), result["by_pair"], strict=True), 1):
        yield line(
            i,
            f"{a['mean_score']:,.2f}",
            f"{b['mean_score']:,.2f}",
            effect(changed),
            f"{a['arrivals']['2048']}/200 → {b['arrivals']['2048']}/200",
            f"{a['arrivals']['4096']}/200 → {b['arrivals']['4096']}/200",
        )
    acol, bcol = map(list, zip(*groups(data), strict=True))
    amean, bmean = (mean(row["mean_score"] for row in col) for col in (acol, bcol))
    yield ""
    yield (
        f"構造別平均はA {amean:,.2f}点、B {bmean:,.2f}点。"
        f"6組の対応差は **{effect(score)}点**（共通seed 95%）。"
    )
    yield f"Aに対する相対差は{100 * (bmean / amean - 1):+.2f}%。"
    yield f"独立6組の参考95%区間は **{interval(result['independent_six_pairs_t95'])}点**。"
    yield "共通200 seedを6組同時に20,000回再抽出した。独立学習反復は6組。"
    yield "Phase 7.16の3組は同一ゲーム数の比較で、別の評価seedを使用した。"
    yield ""
    for tile in ("2048", "4096"):
        high = data["comparison"][tile]
        a, b = (sum(row[i] for row in high["counts_a_b"]) for i in (0, 1))
        band = high["effect"]
        yield (
            f"- {tile}以上はA {a}/1,200（{a / 12:.2f}%）、B {b}/1,200（{b / 12:.2f}%）。"
            f"B−Aは{effect(band['paired_shared_seed'], 100)}ポイント。"
            f"独立6組は{interval(band['independent_six_pairs_t95'], 100)}ポイント。"
        )
    yield ""
    yield "各条件の推論費用は候補列挙を含む1手あたりの時間。"
    yield ""
    yield line(
        "条件",
        "中央値",
        "最高",
        "最大タイル",
        "≥512",
        "≥1024",
        "≥8192",
        "平均手数",
        "自然／上限",
        "平均／P95 ms",
        "平均節点",
    )
    yield line("---", *("---:" for _ in range(10)))
    for name in (k for pair_ in data["pairs"] for k in pair_):
        row = evaluation[name]
        yield line(
            name.removeprefix("phase717-"),
            row["median_score"],
            row["best_score"],
            row["max_tile"],
            *(f"{row['arrivals'][t]}/200" for t in ("512", "1024", "8192")),
            f"{row['mean_moves']:.2f}",
            f"{row['natural_ends']}/{row['step_caps']}",
            f"{row['mean_inference_ms']:.4f}／{row['p95_inference_ms']:.4f}",
            f"{row['mean_nodes']:.2f}",
        )
    yield ""
    yield "## 学習CPU時間と経験量"
    yield ""
    yield line("構造", "CPU秒", "実経過秒", "ゲーム", "総操作", "勾配更新", "Neural-2 P95 ms/手")
    yield line("---", *("---:" for _ in range(6)))
    for archive, tested, title in (("mlp", acol, "A MLP"), ("local", bcol, "B 局所特徴")):
        rows = [r for r in fit.values() if r["architecture"] == archive]
        totals = {
            k: sum(r[k] for r in rows)
            for k in (
                "cpu_seconds",
                "wall_seconds",
                "games",
                "steps",
                "updates",
            )
        }
        p95 = [r["p95_inference_ms"] for r in tested]
        yield line(
            title,
            f"{totals['cpu_seconds']:.4f}",
            f"{totals['wall_seconds']:.2f}",
            f"{totals['games']:,}",
            f"{totals['steps']:,}",
            f"{totals['updates']:,}",
            f"{min(p95):.4f}〜{max(p95):.4f}",
        )
    yield ""
    yield line(
        "条件",
        "CPU秒",
        "実経過秒",
        "ゲーム",
        "手数",
        "更新／同期",
        "ゲーム/CPU秒",
        "手/CPU秒",
        "更新/CPU秒",
        "≥1024盤面",
        "≥2048ゲーム",
        "RSS MiB",
        "容量 MiB",
    )
    yield line("---", *("---:" for _ in range(12)))
    for name in (k for pair_ in data["pairs"] for k in pair_):
        row = fit[name]
        yield line(
            name.removeprefix("phase717-"),
            f"{row['cpu_seconds']:.4f}",
            f"{row['wall_seconds']:.3f}",
            row["games"],
            row["steps"],
            f"{row['updates']}/{row['syncs']}",
            f"{row['games_per_cpu_s']:.2f}",
            f"{row['steps_per_cpu_s']:.2f}",
            f"{row['updates_per_cpu_s']:.2f}",
            row["afterstates_ge1024"],
            f"{row['archive']['arrivals']['2048']}/{row['games']}",
            f"{row['peak_rss_bytes'] / MIB:.2f}",
            f"{row['bytes'] / MIB:.2f}",
        )
    yield ""
    yield (
        f"最大CPU超過は{data['max_overrun_seconds']:.4f}秒、"
        f"最大組内CPU差は{data['max_abs_cpu_gap_seconds']:.4f}秒。"
    )
    aligned = data["equal_cpu_tolerance_met"]
    yield f"事前登録した3秒の許容範囲への適合は **{'全組適合' if aligned else '不適合'}**。"
    yield "ゲーム終了境界を用いるため、OSの処理時間の揺らぎで終了ゲーム数は変動し得る。"
    yield "評価の推論時間には別枠を使用したため、学習時のCPU予算と評価時の推論費用を分けて扱う。"
    yield ""
    init_cpu = sum(t["initialization_cpu_seconds"] for t in fit.values())
    init_wall = sum(t["initialization_wall_seconds"] for t in fit.values())
    closing = [
        t[key] for t in fit.values() for key in ("publication", "final_checkpoint_and_digest")
    ]
    close_cpu, close_wall = (sum(r[key] for r in closing) / SECOND for key in ("cpu_ns", "wall_ns"))
    e = data["evaluation_segment"]
    yield f"別計測の初期化はCPU {init_cpu:.3f}秒・実経過{init_wall:.3f}秒。"
    yield f"最終保存・確認はCPU {close_cpu:.3f}秒・実経過{close_wall:.3f}秒。"
    yield f"独立評価はCPU {e['cpu_ns'] / SECOND:.2f}秒・実経過{e['wall_ns'] / SECOND:.2f}秒。"
    yield "TD誤差、Huber、勾配ノルム、価値と目標の分布、区間別学習得点を集計JSONに収録した。"
    yield "学習曲線の点はCPUの5秒区間または100ゲーム区間の平均。終端の区間は件数が少ない。"
    yield ""
    yield "## 判定と次の研究"
    yield ""
    if not aligned:
        yield "CPU時間差が許容範囲を超えたため、今回の条件での厳密な等CPU予算比較は保留する。"
        yield "保存済みCPU区間と処理費用を確認し、予算の一致を先に確かめることを推奨する。"
    elif lower > 0 and score["mean_difference"] > 0:
        yield "主要指標は等CPU予算での再現性を支持した。Bを新しい主研究候補にする。"
        yield "次は1,000〜5,000ゲームの学習曲線と、2048以上の到達率・推論費用を検討する。"
        yield "実運用での費用対効果を測るには、同じ推論CPU予算での比較も候補になる。"
    elif score["mean_difference"] < 0:
        yield "今回の実測では、同一学習CPU予算でのBの得点優位性は支持されなかった。"
        yield "次は保存済み記録から効率差を分析し、計算量の小さい局所表現を研究候補にする。"
    else:
        yield "得点差の点推定は改善方向。初期化をまたぐ再現性は未確定で、採用はHOLDとする。"
        yield "追加反復を始める前に、組間のばらつきと計算費用から必要な反復数を見積もる。"
    yield ""
    yield "## 観戦"
    yield ""
    yield "```powershell"
    yield r".\.venv\Scripts\python.exe -m scripts.phase717_view --port 18770"
    yield "```"
    yield ""
    yield "共通seedの1・4・8面、6組の学習ゲーム、CPU時間、到達ゲーム、2種類の学習曲線を表示する。"
    yield "[観戦URL](http://127.0.0.1:18770/) · [8面](../artifacts/phase717/arena-8.png)"
    yield (
        "[CPU曲線](../artifacts/phase717/growth-cpu.png) · "
        "[ゲーム数曲線](../artifacts/phase717/growth-games.png)"
    )


def main():
    _, source = registered()
    gate, before, after, tests, wheel = (
        read(ROOT / f"{s}.json")
        for s in (
            "technical-gate",
            "protection-before",
            "protection-after",
            "tests",
            "quality",
        )
    )
    require(before == after and after["unchanged"], "Old assets changed")
    require(tests["tests"] == 653 and tests["collected_nodeids_exact_match"], "Tests differ")
    require(wheel["lint"] and wheel["package_and_replay_bytes_verified"], "Quality audit differs")
    require(gate["source"] == source, "Gate source differs")
    segments = [read(path) for path in sorted(ROOT.glob("segment-*.json"))]
    status = "complete" if gate["passed"] else "technical-only"
    require(segments[-1]["status"] == status, "Study did not complete")
    modified = subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=CDMRTUXB", BASE]
    )
    require(not modified.strip(), "Baseline tracked assets changed")
    proofs = [read(path) for path in ROOT.glob("*-resources.json")]
    elapsed = time.time() - read(ROOT / "session.json")["start_epoch"]
    rss = max(r["peak_tree_rss_bytes"] for r in proofs)
    research, size = spent(), bytes_used(ROOT, RUN)
    require(
        elapsed < 7200 and rss < 1024**3 and research < 1800 and size < 2 * 1024**3,
        "Safety budget exceeded",
    )
    text = [
        "# Phase 7.17 局所特徴型Neural Afterstate Value Networkの独立再現・等CPU時間比較",
        "",
        f"基準 `{BASE}`。実験ソース `{source}`。実行結果 **{status}**。",
        "",
        "Aは20,609パラメータの従来MLP、Bは18,705パラメータの17パターン共有局所特徴型。",
        "Phase 7.16の構造、Neural-1＋εによる経験収集、1手TDを継承した。",
        "組内の学習seed列は共通。60 CPU秒に達した最初のゲーム境界を停止条件とした。",
        "",
        "## 技術検証と計算予算",
        "",
        "1プロセスで `process_time_ns` のユーザー＋カーネル時間を測定した。",
        "待機区間で実経過とCPU時間を区別し、負荷区間のCPU時間をOSのユーザー＋カーネル計測値と照合した。",
        "A/B各24ゲームの旧版・無中断・途中再開で保存操作、得点、学習更新、重み、Adam、FIFO、乱数が一致した。",
        "再開時のCPU・実経過は確定済みの区間記録から引き継いだ。",
    ]
    for name, p in gate["models"].items():
        timed = p["timed"]
        text.append(
            f"{name}の停止試験は{timed['games']}ゲーム、CPU {timed['cpu_ns'] / SECOND:.4f}秒、"
            f"実経過{timed['wall_ns'] / SECOND:.4f}秒、"
            f"超過{p['budget_overrun_ns'] / SECOND:.4f}秒。"
        )
    forecast = gate["forecast_research_seconds"]
    decision = "PASS" if gate["passed"] else "HOLD"
    technical = gate["technical_games_verified"]
    text += [
        f"技術{technical:,}ゲームを再生照合した。固定ゲート **{decision}**。",
        f"技術・予備込み{forecast:.2f}秒（境界1,750秒）、Phase外挿{gate['forecast_phase_seconds']:.2f}秒。",
        f"学習外挿{gate['training_seconds']:.2f}秒、独立評価外挿{sum(gate['evaluation_seconds'].values()):.2f}秒、"
        f"容量外挿{gate['forecast_artifact_bytes'] / MIB:.2f} MiB。",
        "",
    ]
    verified, observed = {"training_games": 0, "evaluation_games": 0}, None
    if gate["passed"]:
        result, observed = (read(ROOT / f"{s}.json") for s in ("results", "browser"))
        verified = result["verified"]
        require(
            verified["evaluation_games"] == 2400 and len(result["training"]) == 12,
            "Formal results differ",
        )
        require(observed["modes"] == [1, 4, 8] and observed["read_only"], "Browser audit differs")
        text.extend(formal(result))
    else:
        text.extend(
            (
                "## 技術検証のみ完了",
                "",
                "固定ゲートに従い正式学習と独立評価は0件。攻略性能と到達率は未評価。",
                "次は外挿に効いた処理費用を分析し、同じ計算予算で実行できる候補を検討する。",
            )
        )
    study_peak = max(s["peak_python_rss_bytes"] for s in segments)
    attempts = tests["legacy_timed_attempts"]
    text.extend(
        (
            "",
            "## 最終監査",
            "",
            f"旧資産{after['files']:,}件のSHA-256が事前・事後で一致した。",
            "基準649件と追加4件の全653 pytest成功。"
            f"旧99面アリーナ時限14テストは{len(attempts)}試行、初回失敗{attempts[0]['failures']}件。",
            "ruff lint、変更ファイルの書式、wheelを確認した。"
            f"既存の書式指摘{wheel['legacy_format_findings']}件は維持した。",
            f"研究処理{research:.2f}秒、Phase全体{elapsed:.2f}秒。"
            f"全監視最大RSS {rss / MIB:.2f} MiB。",
            f"学習プロセス最大Python RSS {study_peak / MIB:.2f} MiB。",
            f"新規成果物{size / MIB:.2f} MiB。CPU affinityは最大2。",
            "",
            "[事前登録](phase717-protocol.md) · "
            "[技術ゲート](../artifacts/phase717/technical-gate.json)",
            "[事前照合](../artifacts/phase717/protection-before.json) · "
            "[事後照合](../artifacts/phase717/protection-after.json)",
            "[pytest](../artifacts/phase717/tests.json) · "
            "[ruff・wheel](../artifacts/phase717/quality.json)",
            "[seed監査](../artifacts/phase717/seed-audit.json) · "
            "[完了監査](../artifacts/phase717/completion-audit.json)",
        )
    )
    if observed:
        text.extend(
            (
                "[集計とリプレイ索引](../artifacts/phase717/results.json)",
                "[1920×1080 Chromium監査](../artifacts/phase717/browser.json)",
            )
        )
    path = Path("docs/phase717-report.md")
    content = "\n".join(text) + "\n"
    links = re.findall(r"\]\(([^)]+)\)", content)
    for link in links:
        if not link.startswith("http://") and "completion-audit" not in link:
            require((path.parent / link).is_file(), f"Report link missing: {link}")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    write_json(
        ROOT / "completion-audit.json",
        {
            "baseline": BASE,
            "registered_source": source,
            "status": status,
            "formal": verified,
            "technical_games": technical,
            "protected_files": after["files"],
            "tests": tests["tests"],
            "legacy_attempts": tests["legacy_timed_attempts"],
            "checked_links": len(links),
            "research_seconds": research,
            "phase_seconds": elapsed,
            "artifact_bytes": size,
            "max_tree_rss_bytes": rss,
            "study_python_peak_rss": max(s["peak_python_rss_bytes"] for s in segments),
        },
    )


if __name__ == "__main__":
    main()
