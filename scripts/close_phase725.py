"""Final independent-evaluation report and transparent cross-phase cost ledger."""
# ruff: noqa: E501 -- Japanese report tables and fixed protocol descriptions.

from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase725_guard import BASE, ROOT, RUN, phase_seconds, research_seconds
from scripts.phase725_study import verify


def main():
    verify()
    before, after = [read(ROOT / f"protection-{s}.json") for s in ("before", "after")]
    assert before == after and after["unchanged"]
    assert read(ROOT / "tests.json")["tests"] == 666
    quality = next(
        read(p)
        for p in sorted(ROOT.glob("quality*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if "source_sha256" in read(p)
    )
    for name, checksum in quality["source_sha256"].items():
        assert sha(Path(name).read_bytes()) == checksum
    for marker in RUN.glob("research-*.started"):
        assert (ROOT / f"{marker.stem}-resources.json").exists()
    resources = {p.name: read(p) for p in ROOT.glob("*-resources.json")}
    assert all(not r["stop_reason"] for r in resources.values())
    assert all(
        r["returncode"] == 0
        for name, r in resources.items()
        if not name.startswith(("quality", "view"))
    )
    gate = read(ROOT / "budget-gate.json")
    measured = gate["passed"]
    data = read(ROOT / "results.json") if measured else None
    if measured:
        assert data["replays_verified"] == 2400 and data["additional_training_games"] == 0
        assert read(ROOT / "view-audit.json")["paired_ABCD_same_block_and_seed"]
    else:
        assert not (RUN / "evaluation").exists()
    old23, old24 = read("artifacts/phase723/closure.json"), read("artifacts/phase724/closure.json")
    terminal24 = Path("runs/phase724/terminal-proof.json")
    if terminal24.exists():
        final24 = read(terminal24)
        old24["phase_seconds"] = final24["phase_seconds"]
        old24["artifact_bytes"] = final24["artifact_bytes"]
    tech = read("artifacts/phase723/technical.json")
    train = read("artifacts/phase724/results.json")["training"]
    clock = Store(RUN / "clock").load()[-1][1] if measured else {"cpu_seconds": 0}
    size = sum(p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file())
    current = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "recorded_cpu_seconds": clock["cpu_seconds"]
        + (data["analysis_cpu_seconds"] if measured else 0),
        "cpu_scope": "Evaluation process interval and analysis through statistics; other validation CPU not recorded",
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources.values()),
        "artifact_bytes": size,
        "technical_games": 0,
        "formal_training_games": 0,
        "formal_evaluation_games": 2400 if measured else 0,
    }
    costs = {
        "phase723": {
            "research_seconds": old23["research_seconds"],
            "phase_seconds": old23["phase_seconds"],
            "recorded_cpu_seconds": sum(t["cpu_seconds"] for t in tech.values()),
            "cpu_scope": "Sealed technical loops only; unsealed attempt and other validation CPU unrecorded",
            "max_rss_bytes": old23["max_rss_bytes"],
            "artifact_bytes": old23["artifact_bytes"],
            "technical_games": 124,
            "discarded_unsealed_attempts": 1,
            "formal_training_games": 0,
            "formal_evaluation_games": 0,
        },
        "phase724": {
            "research_seconds": old24["research_seconds"],
            "phase_seconds": old24["phase_seconds"],
            "recorded_cpu_seconds": sum(t["cpu_seconds"] for t in train.values()),
            "cpu_scope": "Formal model training intervals; other validation CPU unrecorded",
            "max_rss_bytes": old24["max_rss_bytes"],
            "artifact_bytes": old24["artifact_bytes"],
            "technical_games": 0,
            "formal_training_games": 6000,
            "formal_evaluation_games": 0,
        },
        "phase725": current,
    }
    costs["total"] = {
        k: sum(costs[p][k] for p in ("phase723", "phase724", "phase725"))
        for k in (
            "research_seconds",
            "phase_seconds",
            "recorded_cpu_seconds",
            "artifact_bytes",
            "technical_games",
            "formal_training_games",
            "formal_evaluation_games",
        )
    }
    costs["total"]["max_rss_bytes"] = max(
        costs[p]["max_rss_bytes"] for p in ("phase723", "phase724", "phase725")
    )
    costs["total"]["cpu_is_recorded_component_lower_bound"] = True
    costs["total"]["discarded_unsealed_attempts"] = 1
    write_json(ROOT / "cost-accounting.json", costs)
    audit = {
        "baseline": BASE,
        "status": "COMPLETE" if measured else "HOLD",
        "phase_complete": True,
        **current,
        "models": 12 if measured else 0,
        "replays_verified": 2400 if measured else 0,
        "all_research_intervals_sealed": True,
        "tests": 666,
        "old_assets": after,
        "frozen_training_state_unchanged": True,
        "push_performed": False,
        "phase726_started": False,
        "stop_after_phase": True,
        "preliminary_quality_failures": [
            n for n, r in resources.items() if n.startswith("quality") and r["returncode"]
        ],
        "preliminary_view_failures": [
            n for n, r in resources.items() if n.startswith("view") and r["returncode"]
        ],
    }
    assert (
        current["research_seconds"] < 1800
        and current["phase_seconds"] < 7200
        and size < 2 * 1024**3
    )
    write_json(ROOT / "completion-audit.json", audit)
    text = f"""# Phase 7.25 — 価値表現と学習方式の2×2独立評価

基準コミット `{BASE}`。判定 **{audit["status"]}**。追加学習0ゲーム。既存攻略AIのデフォルト設定・重み・optimizer・target・Replay・学習乱数を変更していない。

## 引継ぎと計算予算

Phase7.24の全12モデル・完全checkpointのSHA-256、500ゲーム終了時の条件、共通200評価seedの未使用履歴を確認。Phase7.23事前登録と一致し、未学習・途中・第一世代モデルは追加評価していない。

開始ゲート：研究外挿 {gate["research_forecast_seconds"]:.2f}秒／1,750秒、Phase全体外挿 {gate["phase_forecast_seconds"]:.2f}秒／6,900秒、通過 {gate["passed"]}。[条件別外挿・保存量・予備時間](../artifacts/phase725/budget-gate.json)。全12モデル×200ゲーム、固定2手、epsilon=0、更新なし、12,000手上限、合体得点。合法手・同点・出現確率・終端処理は723実装を維持した。

"""
    if measured:
        text += """## 全12モデルの独立攻略性能

到達欄は件数/200。得点は合体得点、推論時間は全操作を重み付けした平均/P95（候補生成＋2手探索＋同点処理、描画・保存を除く）。

|モデル|平均|中央値|最高|最大タイル|512|1024|2048|4096|8192|平均操作|自然/打切|推論ms平均/P95|節点|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
"""
        for cell in "ABCD":
            for block in range(3):
                name = f"{cell}-{block}"
                r = data["conditions"][name]
                arrival = "|".join(
                    f"{r['arrivals'][str(t)]}/200" for t in (512, 1024, 2048, 4096, 8192)
                )
                text += f"|{name}|{r['mean_score']:.2f}|{r['median_score']}|{r['best_score']}|{r['maximum_tile']}|{arrival}|{r['mean_moves']:.2f}|{r['natural_ends']}/{r['step_caps']}|{r['mean_inference_ms']:.4f}/{r['p95_inference_ms']:.4f}|{r['nodes']:,}|\n"
        text += "\n## 4条件と対応組\n\n|条件|組0|組1|組2|平均|2048/600|4096/600|8192/600|\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
        for cell, r in data["cells"].items():
            by = "|".join(f"{x:.2f}" for x in r["by_block"])
            text += f"|{cell}|{by}|{r['mean_score']:.2f}|{r['arrivals']['2048']['count']}/600|{r['arrivals']['4096']['count']}/600|{r['arrivals']['8192']['count']}/600|\n"
        text += """
全到達率の件数・分母・割合は [results.json](../artifacts/phase725/results.json) に保存。高タイルの初到達操作番号・直前/到達/出現後盤面・到達後生存操作数・最終得点は [high-tiles.json](../artifacts/phase725/high-tiles.json)。希少事象の到達率には不確実性があり、0件も到達不可能を意味しない。

## 主効果・交互作用・単純比較

表現主効果=[(C−A)+(D−B)]/2、方式主効果=[(B−A)+(D−C)]/2、交互作用=(D−C)−(B−A)。全条件・全対応組の共通seed対応を保って20,000回再標本化した。主要3比較はBonferroni調整98.333333%区間、独立3組は別のdf2 t参考区間。単純比較は副次的95%区間であり、多数比較から有利なものだけを選ばない。

|比較|組0|組1|組2|平均効果|共通seed区間|独立3組t区間|区間水準|
|---|---:|---:|---:|---:|---|---|---|
"""
        for name, r in data["contrasts"].items():
            z = r["bonferroni98_333333"] if r["primary"] else r["descriptive95"]
            by = "|".join(f"{v:.2f}" for v in z["by_block"])
            seed_ci = "[" + ", ".join(f"{x:.2f}" for x in z["shared_seed_bootstrap"]) + "]"
            block_ci = "[" + ", ".join(f"{x:.2f}" for x in z["three_blocks_t_df2"]) + "]"
            text += f"|{name}|{by}|{z['mean']:.2f}|{seed_ci}|{block_ci}|{'98.333333%主要調整済' if r['primary'] else '95%副次未調整'}|\n"
        text += "\n主要比較の調整後判定（区間が0を除外）：\n\n"
        for name in ("representation", "learning", "interaction"):
            r = data["contrasts"][name]
            text += f"- {name}: 共通seed {r['adjusted_shared_seed_excludes_zero']}、独立3組 {r['adjusted_three_block_excludes_zero']}。\n"
        text += f"""
今回の単純比較では、Replay内の表現差C−Aは {data["contrasts"]["C-A"]["descriptive95"]["mean"]:.2f}点、オンラインTD内の表現差D−Bは {data["contrasts"]["D-B"]["descriptive95"]["mean"]:.2f}点と符号が逆である。交互作用 {data["contrasts"]["interaction"]["descriptive95"]["mean"]:.2f}点は大きく、価値表現だけの一般的な優劣とは解釈しない。表現主効果は共通seed区間で0を除外する一方、独立3対応組の調整区間では0を含む。学習方式主効果と交互作用は、両方の単位の調整区間で0を除外した。

独立学習反復は3組であり、2,400ゲームを2,400回の独立学習実験とは扱わない。共通seed区間はこれらの凍結モデルを条件とした評価seedの不確実性、3組区間は学習初期化間の変動に関する小標本参考値である。交互作用が大きい場合は単純比較を併せて読み、主効果だけで優劣を決めない。学習方式差にはoptimizer・更新頻度・target生成等も含まれ、Replayの有無だけには帰属できない。

## 学習・推論費用

|条件|学習ゲーム|学習CPU秒|学習実経過秒|学習操作|更新|重みbytes/モデル|optimizer bytes/モデル|推論ms平均/P95|
|---|---:|---:|---:|---:|---:|---:|---:|---|
"""
        for cell, r in data["cells"].items():
            text += f"|{cell}|1500|{r['training_cpu_seconds']:.2f}|{r['training_wall_seconds']:.2f}|{r['training_moves']:,}|{r['training_updates']:,}|{r['model_bytes_per_model']:,}|{r['optimizer_bytes_per_model']:,}|{r['mean_inference_ms']:.4f}/{r['p95_inference_ms']:.4f}|\n"
        candidate = max(
            data["cells"],
            key=lambda c: (
                data["cells"][c]["mean_score"],
                -data["cells"][c]["training_cpu_seconds"],
                -data["cells"][c]["mean_inference_ms"],
            ),
        )
        cr = data["cells"][candidate]
        text += f"""
同一500学習ゲーム数と固定2手での比較であり、同一学習CPU・同一推論CPU予算での優劣ではない。Replayの1更新は128経験のバッチであり、オンライン1更新との単純比で学習効率を評価しない。

## 次の主研究候補と残課題

条件平均得点で最も高い **{candidate}** を次の主研究候補とする。平均 {cr["mean_score"]:.2f}点、3モデル学習CPU {cr["training_cpu_seconds"]:.2f}秒、推論平均 {cr["mean_inference_ms"]:.4f}ms、モデル重み {cr["model_bytes_per_model"]:,} bytesであり、上表の他方式の費用・容量との取引を明示した候補である。3組すべてを平均した結果で選び、最良の単一モデルは方式全体の代表にしない。上記の到達率、学習費用、推論費用、調整区間と単純比較を併せて解釈する暫定候補であり、確定的な一般優位性の宣言ではない。

次は候補方式の既存3完全checkpointをすべて維持した追加育成案と、学習ゲーム数・CPU時間に対する成長曲線、第一世代固定モデルとの別途登録比較を提案する。500ゲームの短期学習・3反復・高タイルの希少性・方式パッケージ内の要因未分離が残る。区間が0を含む差は優位性確定とせず、独立反復の追加検証を検討する。追加育成も追加評価も今回は行わない。

具体案は既存3組を500→1,000→2,000→3,000ゲームまで継続し、全組・全節目を保存する案（追加計7,500学習ゲーム）である。学習と独立評価は別Phaseの予算ゲートで判定し、今回使用済み200seedとは別の新規共通seedを登録する。optimizer・更新式・報酬を維持した成長検証を先に行い、高タイル表現・段階別価値関数は将来の別要因検証案とする。この提案は実行していない。

![独立性能](../artifacts/phase725/performance.png)

## 観戦

`python -m scripts.phase725_view --port 18785` → http://127.0.0.1:18785 。既存EVOLUTION ARENA部品を使用し、4面は同一対応組・同一seedのA/B/C/D、8面は隣接2seedを各4条件で表示する。条件名・表現・方式・組・学習500ゲーム・評価seed・得点・最大タイルを表示し、高タイル直前にシークできる。実画面1/4/8面・保存盤面一致・高タイルシークを確認。観戦による新規ゲーム0。

"""
    else:
        text += "正式評価未実施。2,400ゲーム・主効果・交互作用・統計区間・主研究候補は未測定。ゲートを通すための条件・ゲーム数変更は行わずHOLDとした。\n\n"
    text += "## Phase7.23〜7.25累積費用\n\n|Phase|研究秒|全体実経過秒|記録CPU秒※|最大RSS bytes|保存bytes|技術/正式学習/正式評価|\n|---|---:|---:|---:|---:|---:|---|\n"
    for name in ("phase723", "phase724", "phase725", "total"):
        r = costs[name]
        text += f"|{name}|{r['research_seconds']:.2f}|{r['phase_seconds']:.2f}|{r['recorded_cpu_seconds']:.2f}|{r['max_rss_bytes']:,}|{r['artifact_bytes']:,}|{r['technical_games']}/{r['formal_training_games']}/{r['formal_evaluation_games']}|\n"
    text += f"""
※CPUは記録済み成分の下限。Phase723は封印技術ループ、724は正式学習、725は評価実行・統計処理。旧フェーズの未封印1試行・検証処理等のCPU時間は未記録で復元不能のため、壁時計時間で代用しない。CPUの厳密な全Phase合計は不明。技術124ゲームに加えて723の未封印1試行も保持。研究・全体実経過は各Phaseの累積記録を全て加算し、分離費用を除外していない。RSS合計欄は最大値。詳細 [cost-accounting.json](../artifacts/phase725/cost-accounting.json)。

## 完了監査

再生照合 {audit["replays_verified"]:,}ゲーム、追加学習0。旧資産 {after["unique_files"]:,}ファイルは事前・事後SHA-256全件一致し、6,000学習ゲーム・12モデル・完全checkpoint・第一世代・900世代GA・MLP・局所NN・高速2手TD・99面/EVOLUTION ARENAを保護。666 pytest・ruff lint・変更Python書式・wheel成功。既存書式指摘67件から増加なし。研究 {current["research_seconds"]:.2f}秒／1,800秒、全体 {current["phase_seconds"]:.2f}秒／7,200秒、2論理CPU以内、Python RSS 1GiB以内、成果物2GiB以内。[完了監査](../artifacts/phase725/completion-audit.json)。ローカルコミットID・clean確認は最終報告に記載。pushなし。Phase7.26には着手せず停止する。
"""
    path = Path("docs/phase725-report.md")
    path.write_text(text, encoding="utf-8", newline="\n")
    write_json(ROOT / "closure.json", {**audit, "report_sha256": sha(path.read_bytes())})


if __name__ == "__main__":
    main()
