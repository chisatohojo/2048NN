"""Prepare the Phase 7.16 report from verified, immutable evidence."""

import re
import subprocess
import time
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase710_config import require
from scripts.phase716_config import ROOT, RUN, read, registered
from scripts.phase716_guard import BASE, spent

MIB = 1024**2


def effect(x, scale=1):
    low, high = x["interval_95"]
    return f"{scale * x['mean_difference']:+,.2f}［{scale * low:+,.2f}, {scale * high:+,.2f}］"


def reference_interval(x, scale=1):
    low, high = x["independent_three_pairs_t95"]
    return f"［{scale * low:+,.2f}, {scale * high:+,.2f}］"


def performance(result, browser):
    comparisons, evals, fits = (result[k] for k in ("comparisons", "evaluation", "training"))
    score = comparisons["neural2_B_minus_A"]["score"]
    effect_positive = score["paired_shared_seed"]["interval_95"][0] > 0
    robust = score["independent_three_pairs_t95"][0] > 0
    yield "## 正式評価"
    yield ""
    yield "3対応組・6モデルを各1,000ゲーム学習し、凍結重みを深さ1/2の12条件で共通200 seed評価した。"
    yield (
        "訓練6,000・独立評価2,400の全8,400ゲームで、順序付き操作・タイル出現・得点・終了状態"
        "・乱数を照合した。"
    )
    yield ""
    yield (
        "| 組・構造・評価 | 平均 | 中央値 | 最高 | 最大 | ≥512 | ≥1024 | ≥2048 | ≥4096 | ≥819"
        "2 | 平均手数 | 自然終了／打切り | 平均／P95 ms | 平均節点 |"
    )
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for condition, x in evals.items():
        _, kind, number, depth = condition.split("-")
        kind = "A MLP" if kind == "mlp" else "B 局所"
        arrivals = " | ".join(f"{n}/{x['games']}" for n in x["arrivals"].values())
        yield (
            f"| {number} {kind} Neural-{depth[-1]} | {x['mean_score']:,.2f} | "
            f"{x['median_score']:,.0f} | "
            f"{x['best_score']:,} | {x['max_tile']} | {arrivals} | {x['mean_moves']:.2f} | "
            f"{x['natural_ends']}/{x['step_caps']} | {x['mean_inference_ms']:.4f}／"
            f"{x['p95_inference_ms']:.4f} | "
            f"{x['mean_nodes']:.2f} |"
        )
    yield ""
    yield "| 平均得点の対応差［95%］ | 組1 | 組2 | 組3 | 共通seed・3組平均 | 独立3組の参考95%区間 |"
    yield "|---|---:|---:|---:|---:|---:|"
    titles = {
        "neural2_B_minus_A": "**Neural-2 B−A（主要）**",
        "neural1_B_minus_A": "Neural-1 B−A",
        "mlp_neural2_minus_neural1": "A 2手−1手",
        "local_neural2_minus_neural1": "B 2手−1手",
    }
    for name, title in titles.items():
        x = comparisons[name]["score"]
        cells = [
            *(effect(v) for v in x["by_pair"]),
            effect(x["paired_shared_seed"]),
            reference_interval(x),
        ]
        yield f"| {title} | {' | '.join(cells)} |"
    yield ""
    yield (
        "20,000回の百分位ブートストラップは3組に同じseed再抽出順を用い、独立学習反復は3組とし"
        "て扱った。"
    )
    yield (
        "独立3組は自由度2のt参考区間。構造が異なり初期重みは独立。同一ゲーム数の比較で、実行"
        "時間と更新回数は異なる。"
    )
    yield ""
    for arm in ("neural1", "neural2"):
        for tile in ("2048", "4096"):
            value = comparisons[f"{arm}_B_minus_A"][tile]
            counts = value["counts_a_b"]
            a, b = (sum(c[i] for c in counts) for i in (0, 1))
            changed = value["differences"]
            yield (
                f"- {arm.upper()} {tile}以上はA {a}/600（{a / 6:.2f}%）、B {b}/600（"
                f"{b / 6:.2f}%）。"
                f"B−Aは{effect(changed['paired_shared_seed'], 100)}ポイント、独立3組"
                f"{reference_interval(changed, 100)}。"
            )
    yield ""
    yield "Neural-2の2048以上到達件数を組別に示す。各セルの分母は200。"
    yield ""
    yield "| 条件 | 組1 | 組2 | 組3 |"
    yield "|---|---:|---:|---:|"
    counts = comparisons["neural2_B_minus_A"]["2048"]["counts_a_b"]
    for index, title in enumerate(("A MLP", "B 局所特徴")):
        yield f"| {title} | " + " | ".join(f"{row[index]}/200" for row in counts) + " |"
    yield ""
    yield "## 学習費用と診断"
    yield ""
    yield (
        "| 系統 | 学習秒 | 操作数 | 勾配更新／同期 | 最高タイル | TD絶対誤差平均 | Huber平均 "
        "| 勾配L2平均 | 重みL2差 | 更新P75 ms | 学習判断 ms/手 | 容量 MiB |"
    )
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for name, x in fits.items():
        diag = x["td"]
        block = x["checkpoints"][-1]
        yield (
            f"| {name.removeprefix('phase716-')} | {x['seconds']:.2f} | {x['steps']:,} | "
            f"{x['updates']:,}／{x['syncs']} | "
            f"{x['archive']['max_tile']} | {diag['td_abs']['mean']:.4f} | "
            f"{diag['loss']['mean']:.4f} | "
            f"{diag['gradient_l2']['mean']:.4f} | {block['weight_l2']:.4f} | "
            f"{x['update_ms_p50_p75_p95'][1]:.3f} | "
            f"{x['action_ms_per_move']:.4f} | {x['bytes'] / MIB:.2f} |"
        )
    yield ""
    train_time = [
        sum(t["seconds"] for t in fits.values() if t["architecture"] == arm)
        for arm in ("mlp", "local")
    ]
    eval_time = sum(e["seconds"] for e in evals.values())
    yield (
        f"学習時間はA {train_time[0]:.2f}秒、B {train_time[1]:.2f}秒"
        f"（{train_time[1] / train_time[0]:.2f}倍）、全独立評価は{eval_time:.2f}秒。"
    )
    for arm, title in (("mlp", "A MLP"), ("local", "B 局所特徴")):
        p95 = [
            e["p95_inference_ms"]
            for name, e in evals.items()
            if f"-{arm}-" in name and name.endswith("neural2")
        ]
        yield f"{title}のNeural-2推論P95は{min(p95):.4f}〜{max(p95):.4f} ms/手。"
    yield ""
    yield (
        "Bの最終保存時に記録した局所活性と局所／全体のパラメータL2差。活性の値は等間隔FIFO抽"
        "出の参考値。"
    )
    yield ""
    for item in fits.values():
        if item["architecture"] == "local":
            local = item["checkpoints"][-1]["local"]
            mean, std, low, high = local["activation_distribution"]
            local_l2 = sum(w * w for w in local["parameter_l2"][:2]) ** 0.5
            global_l2 = sum(w * w for w in local["parameter_l2"][2:]) ** 0.5
            yield (
                f"- 組{item['pair']} Bは局所{local_l2:.3f}、全体{global_l2:.3f}。活性の平均"
                f"{mean:+.3f}、"
                f"SD {std:.3f}、最小{low:+.3f}、最大{high:+.3f}、飽和"
                f"{100 * local['saturated_abs_ge_0_95']:.3f}%。"
            )
    yield ""
    yield (
        "各100ゲームの学習得点、高タイル件数、価値とターゲットの分布、TD誤差、重み履歴を"
        "集計JSONに記録した。"
    )
    yield "記録した更新に非有限値は0件。学習ログの損失や飽和率から攻略性能の原因は特定できない。"
    yield ""
    yield "## 判断と次の研究"
    yield ""
    if robust:
        yield (
            "今回の3組は同一ゲーム数でBの得点改善を支持した。学習費用と希少な高タイルへの効果"
            "には追加の検証が必要。"
        )
        yield (
            "新規seedと追加の独立初期化で、CPU時間を揃えたA/B比較を推奨する。今回は探索的な比"
            "較に留める。"
        )
    elif effect_positive:
        yield (
            "今回の3組に条件付けた共通seed区間で改善方向。独立学習組の区間に0を含むため、構造"
            "の採用・大規模化はHOLDとする。"
        )
        yield (
            "次に検証する場合は、新規seed・追加の独立初期化、等CPU時間と高タイル件数を事前登"
            "録したA/B比較を推奨する。"
        )
    else:
        yield "今回の主要比較はBの改善を確認できず、採用・大規模化はHOLDとする。"
        yield (
            "次に比較する場合は、保存済み盤面で局所表現の価値誤差と推論費用を先に切り分け、構"
            "造の仮説を固定する。"
        )
    yield ""
    yield "## 観戦"
    yield ""
    yield "```powershell"
    yield r".\.venv\Scripts\python.exe -m scripts.phase716_view --port 18769"
    yield "```"
    yield ""
    yield (
        f"1920×1080 Chromiumで独立評価{browser['evaluation_boards_compared']}面と学習"
        f"{browser['training_boards_compared']}面をPython復元盤面と照合した。"
    )
    yield (
        "共通seedの変更、1・4・8面、高タイル到達前、学習曲線、読み取り専用HTTPを確認した。Web"
        "Mは任意のため作成を省略した。"
    )
    yield (
        "[観戦URL](http://127.0.0.1:18769/) · [8面](../artifacts/phase716/arena-8.png) · [学"
        "習曲線](../artifacts/phase716/growth.png)"
    )


def report(gate, workflow, before, after, suite, build, result, view, resources):
    yield "# Phase 7.16 局所盤面特徴型Neural Afterstate Value Networkの研究"
    yield ""
    yield f"基準 `{BASE}`。実験ソース `{gate['source']}`。実行結果 **{workflow}**。"
    yield ""
    if result:
        summary = result["comparisons"]["neural2_B_minus_A"]["score"]
        yield (
            "Neural-2のB−Aは共通seedで"
            f"{effect(summary['paired_shared_seed'])}点（95%）。"
            f"独立3組の参考95%区間は{reference_interval(summary)}点。"
        )
        yield ""
    yield "Aは従来の全盤面MLP 288→64→32→1（20,609パラメータ、82,436バイト）。"
    yield "Bは重複2×2を9個、行4個、列4個の順に取り出し、各72入力を共有72→16に通す。"
    yield "17×16を固定順で連結し、272→64→1で価値を出す（18,705パラメータ、74,820バイト）。"
    yield (
        "両ネットのXavier一様、バイアス0、FP32、tanhと線形出力、既存one-hotの空き・高タイル処"
        "理を固定した。"
    )
    yield "学習は同じNeural-1＋εと1手TD。探索深さと構造は独立に評価した。"
    yield ""
    yield "## 技術検証と予算"
    yield ""
    yield "従来MLPとAを8ゲームずつ照合し、保存操作、タイル、スコア、乱数、リプレイFIFO、"
    yield "TD更新、オンライン・ターゲット重み、Adam状態が一致した。Bは第13ゲームの7手で停止し、"
    yield (
        "途中再開と無中断の全24ゲームで同じ項目が一致した。技術試験の保存120ゲームはすべて再"
        "生照合済み。"
    )
    yield (
        "空セル、入力上限、高タイル、推論と独立式、勾配伝播、終端0、合法手、同点、探索時の乱"
        "数不消費を5テストで確認した。"
    )
    yield ""
    yield (
        "| 構造 | 単盤価値 中央/P95 ms | 128盤価値 中央/P95 ms | 1手／2手判断 中央 ms | TD更"
        "新 中央／P75 ms | 平均手／秒/学習ゲーム | 最大checkpoint MiB |"
    )
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for name, row in gate["models"].items():
        one = "/".join(f"{x:.4f}" for x in row["median_p95_single_value_ms"])
        batch = "/".join(f"{x:.4f}" for x in row["median_p95_128_value_ms"])
        search = "/".join(f"{x[0]:.4f}" for x in row["median_p95_decision_ms"].values())
        td = "/".join(f"{x:.4f}" for x in row["td_update_ms"][:2])
        yield (
            f"| {name} | {one} | {batch} | {search} | {td} | {row['mean_train_moves']:.2f}／"
            f"{row['mean_train_seconds']:.4f} | {row['checkpoint_max_bytes'] / MIB:.2f} |"
        )
    yield ""
    decision = "PASS" if gate["passed"] else "HOLD"
    yield (
        f"予算判定 **{decision}**。学習外挿A/B {gate['training_seconds']['mlp']:.2f}／"
        f"{gate['training_seconds']['local']:.2f}秒、独立評価外挿"
        f"{sum(gate['evaluation_seconds'].values()):.2f}秒。"
    )
    yield (
        f"技術・予備を含め{gate['forecast_research_seconds']:.2f}秒（境界1,750秒）、Phase全体"
        f"{gate['forecast_phase_seconds']:.2f}秒、容量外挿"
        f"{gate['estimated_artifact_bytes'] / MIB:.2f} MiB。"
    )
    yield ""
    if result:
        yield from performance(result, view)
    else:
        yield "## 技術検証のみ完了"
        yield ""
        yield (
            "固定の予算ゲートに従い、正式学習と独立評価は0件。局所特徴の攻略性能、高タイル到"
            "達率、統計区間は未評価。"
        )
        yield (
            "技術費用に基づき、次は上限を固定した上で同じ構造の計算効率を評価するか、別の表現"
            "を事前登録して比較する。"
        )
    yield ""
    yield "## 最終監査"
    yield ""
    yield (
        f"事前・事後のSHA-256は{before['files']:,}件一致。内訳は既存台帳"
        f"{before['inherited']:,}件、Phase 7.15追加{before['phase715']:,}件。"
    )
    first = suite["legacy_timed_attempts"][0]
    yield (
        f"pytest {suite['tests']}件（基準{suite['baseline']}件と追加5件、漏れ・重複0）。旧ア"
        f"リーナの時限14件は初回fail {first['failures']}件、試行"
        f"{len(suite['legacy_timed_attempts'])}回。"
    )
    yield (
        "ruff lint、変更ファイル書式、オフラインwheelを確認。既存書式"
        f"{build['legacy_format_findings']}件を維持。wheel SHA-256 `{build['wheel_sha256']}`"
        "。"
    )
    yield (
        f"研究処理{resources['charged_research_seconds']:.2f}秒、Phase全体は最終監査時"
        f"{resources['phase_seconds']:.2f}秒。"
    )
    yield (
        f"学習プロセス最大Python RSS {resources['study_python_peak_rss'] / MIB:.2f} MiB、全監"
        f"視最大プロセスツリー {resources['max_tree_rss'] / MIB:.2f} MiB、新規成果物 "
        f"{resources['artifact_bytes'] / MIB:.2f} MiB。"
    )
    yield "ハッシュ照合をPhase時間に含め、CPU affinityは2論理CPU。安全上限と累積予算を維持した。"
    yield ""
    yield (
        "[事前登録](phase716-protocol.md) · [seed監査](../artifacts/phase716/seed-audit.json)"
        " · [技術ゲート](../artifacts/phase716/technical-gate.json) · [事前ハッシュ"
        "](../artifacts/phase716/protection-before.json) · [事後ハッシュ"
        "](../artifacts/phase716/protection-after.json) · [pytest"
        "](../artifacts/phase716/tests.json) · [ruff・wheel"
        "](../artifacts/phase716/quality.json) · [完了監査"
        "](../artifacts/phase716/completion-audit.json)"
    )
    if result:
        yield ""
        yield (
            "[正式実験の集計・到達ゲーム索引](../artifacts/phase716/results.json) · [Chromium"
            "監査](../artifacts/phase716/browser.json)"
        )


def main():
    _, source = registered()
    before, after, suite, build, gate = (
        read(ROOT / f"{name}.json")
        for name in ("protection-before", "protection-after", "tests", "quality", "technical-gate")
    )
    require(before == after and after["unchanged"], "Historical protection failed")
    require(suite["tests"] == 649 and suite["collected_nodeids_exact_match"], "Test audit differs")
    require(build["lint"] and build["package_and_replay_bytes_verified"], "Quality audit differs")
    require(gate["source"] == source and gate["technical_games"] == 120, "Technical audit differs")
    segments = [read(f) for f in sorted(ROOT.glob("segment-*.json"))]
    last = segments[-1]
    workflow = "complete" if gate["passed"] else "technical-only"
    require(last["status"] == workflow, "Study is incomplete")
    diff = subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=CDMRTUXB", BASE]
    ).strip()
    require(not diff, "Baseline tracked paths changed")
    result = view = None
    if gate["passed"]:
        result, view = (read(ROOT / f"{name}.json") for name in ("results", "browser"))
        require(
            result["verified"]["replays"] == 8400 and view["modes"] == [1, 4, 8],
            "Formal replay audit differs",
        )
    monitor = [read(path) for path in ROOT.glob("*-resources.json")]
    phase_seconds = time.time() - read(ROOT / "session.json")["start_epoch"]
    resources = {
        "charged_research_seconds": spent(),
        "phase_seconds": phase_seconds,
        "study_python_peak_rss": max(s["peak_python_rss_bytes"] for s in segments),
        "max_tree_rss": max(row["peak_tree_rss_bytes"] for row in monitor),
        "artifact_bytes": bytes_used(ROOT, RUN),
    }
    require(
        resources["charged_research_seconds"] < 1800
        and phase_seconds < 7200
        and resources["max_tree_rss"] < 1024**3
        and resources["artifact_bytes"] < 2 * 1024**3,
        "Safety budget audit failed",
    )
    report_path = Path("docs/phase716-report.md")
    content = (
        "\n".join(report(gate, workflow, before, after, suite, build, result, view, resources))
        + "\n"
    )
    links = re.findall(r"\]\(([^)]+)\)", content)
    for link in links:
        if not link.startswith("http://") and "completion-audit" not in link:
            require((report_path.parent / link).exists(), f"Missing report link: {link}")
    with report_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    write_json(
        ROOT / "completion-audit.json",
        {
            "baseline": BASE,
            "registered_source": source,
            "decision": workflow,
            "formal": result["verified"]
            if result
            else {"training_games": 0, "evaluation_games": 0},
            "technical_games": gate["technical_games"],
            "protected_files": after["files"],
            "tests": suite["tests"],
            "legacy_attempts": suite["legacy_timed_attempts"],
            "checked_links": len(links),
            **resources,
        },
    )


if __name__ == "__main__":
    main()
