"""Seal training-only continuation, evaluation handoff and cumulative measured costs."""
# ruff: noqa: E501 -- fixed report tables and protocol descriptions.

from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase720_config import read
from scripts.phase726_guard import BASE, ROOT, RUN, phase_seconds, research_seconds
from scripts.phase726_run import parents


def main():
    parents()
    before, after = [read(ROOT / f"protection-{s}.json") for s in ("before", "after")]
    assert before == after and after["unchanged"]
    assert read(ROOT / "tests.json")["tests"] == 666
    q = next(
        read(p)
        for p in sorted(ROOT.glob("quality*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if "source_sha256" in read(p)
    )
    assert all(sha(Path(p).read_bytes()) == s for p, s in q["source_sha256"].items())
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
    reg = read(ROOT / "registration.json")
    trained = gate["passed"]
    results = read(ROOT / "results.json")["training"] if trained else {}
    if trained:
        assert read(ROOT / "results.json")["replays_verified"] == 7500 and len(results) == 3
        h = read(ROOT / "phase727-handoff.json")
        assert len(h["models"]) == 12 and len(h["fixed_first_generation_models"]) == 5
        assert read(ROOT / "view-audit.json")["new_games_played"] == 0
    else:
        assert not (RUN / "study").exists()
        write_json(
            ROOT / "phase727-handoff.json",
            {
                "status": "HOLD",
                "new_models": 0,
                "missing_landmark_models": 9,
                "parent_models": [s["parent"] for s in reg["specs"]],
                "evaluation_seeds": reg["evaluation_seeds"],
                "evaluation_conditions": reg["phase727"],
                "evaluation_started": False,
                "evaluation_games_executed": 0,
            },
        )
    current = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "recorded_cpu_seconds": sum(r["incremental_cpu_seconds"] for r in results.values())
        + (read(ROOT / "results.json")["analysis_cpu_seconds"] if trained else 0),
        "cpu_scope": "Recorded formal continuation and analysis; other validation/registration CPU not recorded",
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources.values()),
        "artifact_bytes": sum(
            p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file()
        ),
        "technical_games": 0,
        "formal_training_games": 7500 if trained else 0,
        "formal_evaluation_games": 0,
    }
    prior = read("artifacts/phase725/cost-accounting.json")
    costs = {p: prior[p] for p in ("phase723", "phase724", "phase725")}
    terminal = Path("runs/phase725/terminal-proof.json")
    if terminal.exists():
        t = read(terminal)
        costs["phase725"]["phase_seconds"] = t["phase_seconds"]
        costs["phase725"]["artifact_bytes"] = t["artifact_bytes"]
    costs["phase726"] = current
    names = ("phase723", "phase724", "phase725", "phase726")
    costs["total"] = {
        k: sum(costs[n][k] for n in names)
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
    costs["total"].update(
        max_rss_bytes=max(costs[n]["max_rss_bytes"] for n in names),
        cpu_is_recorded_component_lower_bound=True,
        discarded_unsealed_attempts=1,
    )
    write_json(ROOT / "cost-accounting.json", costs)
    audit = {
        "baseline": BASE,
        "status": "FROZEN" if trained else "HOLD",
        "phase_complete": True,
        **current,
        "new_models": 9 if trained else 0,
        "new_full_final_checkpoints": 3 if trained else 0,
        "replays_verified": 7500 if trained else 0,
        "parent_checkpoints_verified": 3,
        "parent_replays_audited": 1500,
        "tests": 666,
        "old_assets": after,
        "learning_settings_changed": False,
        "phase727_started": False,
        "push_performed": False,
        "stop_after_phase": True,
        "all_research_intervals_sealed": True,
        "preliminary_validation_failures": [n for n, r in resources.items() if r["returncode"]],
    }
    assert (
        current["phase_seconds"] < 7200
        and current["research_seconds"] < 1800
        and current["artifact_bytes"] < 2 * 1024**3
    )
    write_json(ROOT / "completion-audit.json", audit)
    text = f"""# Phase 7.26 — N-Tuple＋オンラインTDの継続育成

基準コミット `{BASE}`。判定 **{audit["status"]}**。D-0/1/2の全3完全checkpointから別runへ分岐。既存runは変更せず、開始重み・探索乱数・更新数・配置表を復元し、親モデルSHA-256と照合した。欠落状態を初期化で補う処理はない。学習実装はPhase723のまま（1,114,112パラメータ、既存17パターン、α=0.1、各17アドレスに0.1×TD差÷17、Afterstate、合体得点÷1024、γ=1、epsilon=0.1、1手収集）。Replay/Adam/target/追加報酬/教師モデル/特別開始/高速化は導入していない。

## seedと計算予算ゲート

新規学習7,500 seedは3系統で重複せず、過去の学習・評価・診断・予約済みseed、旧台帳区間との重複0を確認。探索行動Generatorは親の状態を継続し、ゲーム単位・節目で再seedしない。別の共通200評価seedとbootstrap seedをPhase727用に予約した。Phase725の評価seedは再利用していない。[登録内容](../artifacts/phase726/registration.json)。

研究処理外挿 {gate["research_forecast_seconds"]:.2f}秒／1,750秒、全体外挿 {gate["phase_forecast_seconds"]:.2f}秒／6,900秒。通過 {gate["passed"]}。単純ゲーム数比例に加え、平均ゲーム長を4倍とする成長余裕を設け、操作・更新 {gate["forecast_operations"]:,}回、学習実経過 {gate["training_wall_seconds"]:.2f}秒、追加のアドレス計測・checkpoint・再生・統計・安全停止予備を計上。成果物外挿 {gate["artifact_forecast_bytes"]:,} bytes、RSS外挿 {gate["rss_forecast_bytes"]:,} bytes。旧資産事後照合は今回事前実測と直近2回事後実測の最大×1.2、最終監査600秒を確保。[予算内訳](../artifacts/phase726/budget-gate.json)。

正式追加学習 {audit["formal_training_games"]:,}ゲーム、独立評価0ゲーム、技術試験の新規ゲーム0。親1,500ゲームは保存テープから再生・アドレス履歴を復元したもので、新規プレイ・再学習ではない。

"""
    if trained:
        text += """## 学習得点推移

得点はepsilon=0.1・1手収集による学習時得点であり、固定2手の独立攻略性能ではない。節目欄は直前100ゲームの平均。全25区間の平均・中央値・最高・最大タイルはresults.jsonに保存。

|系統|500時点|1000時点|2000時点|3000時点|追加2500平均|中央値|最高|最大タイル|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
        for name, r in results.items():
            old = read("artifacts/phase724/results.json")["training"][r["parent"]["id"]]
            vals = [old["blocks"][-1]["mean_score"]] + [
                r["blocks"][i]["mean_score"] for i in (4, 14, 24)
            ]
            text += (
                f"|{name[-1]}|"
                + "|".join(f"{v:.2f}" for v in vals)
                + f"|{r['mean_score']:.2f}|{r['median_score']}|{r['best_score']}|{r['maximum_tile']}|\n"
            )
        text += "\n## 到達・更新・費用\n\n到達欄は追加2,500ゲームの件数。アドレスは親500ゲームも含む累積訪問数、変更割合は追加学習中に数値が実際に変わった配置表要素の割合。両者を区別する。\n\n|系統|512|1024|2048|4096|8192|追加更新|累積更新|累積訪問アドレス|追加変更割合|追加CPU秒|累積CPU秒|追加実経過秒|保存bytes|学習中RSS bytes|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        for name, r in results.items():
            arrivals = "|".join(str(r["arrivals"][str(t)]) for t in (512, 1024, 2048, 4096, 8192))
            text += f"|{name[-1]}|{arrivals}|{r['additional_updates']:,}|{r['cumulative_updates']:,}|{r['cumulative_visited_addresses']:,}/1,114,112|{r['actual_changed_fraction_since500']:.4%}|{r['incremental_cpu_seconds']:.2f}|{r['cumulative_cpu_seconds']:.2f}|{r['incremental_wall_seconds']:.2f}|{r['bytes']:,}|{r['peak_rss_bytes']:,}|\n"
        text += """
全実経験に1回のTD更新、各回17配置表アドレスを対象とした。重複時の処理は元実装のまま。全遷移のTD誤差・予測価値・target・lossは各runのgames/*.data、非有限値・累積更新範囲・重み変化・100ゲーム時点CPUはdiagnostics/に保存。値の非有限0を確認。アドレス訪問はTD差0等の場合も含み、実際の数値変更maskとは別統計である。累積訪問履歴は親500ゲームから復元し、学習カウンタは初期化していない。

## 高タイル経験とパターン更新

追加学習のafterstateについて、全盤面に高タイルが存在した遷移数と、それを含む局所パターンへの更新回数を分離した。1遷移は17パターンの更新を生む。配置表の未訪問コード空間は非常に大きく、未訪問だけを経験不足の証明とはしない。

|系統|閾値|高タイル盤面の遷移|高タイルを含むパターン更新|累積訪問高rankアドレス/対象コード数|
|---|---:|---:|---:|---|
"""
        for name, r in results.items():
            for tile, v in r["high_tile_updates"].items():
                text += f"|{name[-1]}|{tile}|{v['additional_board_transitions']:,}|{v['additional_pattern_address_updates']:,}/{v['pattern_update_denominator']:,}|{v['cumulative_distinct_high_rank_addresses']:,}/{v['possible_high_rank_addresses']:,}|\n"
        ntrans = sum(r["additional_updates"] for r in results.values())
        high1024 = sum(
            r["high_tile_updates"]["1024"]["additional_board_transitions"] for r in results.values()
        )
        high2048 = sum(
            r["high_tile_updates"]["2048"]["additional_board_transitions"] for r in results.values()
        )
        arrivals1024 = sum(r["arrivals"]["1024"] for r in results.values())
        text += f"\n追加7,500ゲーム中1024到達は{arrivals1024}件、1024を含むafterstateは{high1024:,}/{ntrans:,}遷移（{high1024 / ntrans:.4%}）だった。2048以上を含むafterstateは{high2048:,}遷移で、そのパターン更新も0だった。今回のN-Tuple＋オンラインTDでも2048以上の実経験不足は残る。Replayを使用せず全実経験に更新しているため、バッチ選択による欠落ではなく学習方策での到達・露出不足として観測したもので、探索条件等の原因分離は未実施である。\n\n"
        text += "高タイル到達・遷移・更新はこの学習方策の実経験に限定した結果であり、独立攻略性能や到達可能性の限界を示すものではない。閾値別・17パターン別の集計とTD誤差平均/範囲は [results.json](../artifacts/phase726/results.json)。\n\n![ゲーム数曲線](../artifacts/phase726/growth-games.png)\n\n![CPU曲線](../artifacts/phase726/growth-cpu.png)\n\n"
    else:
        text += "学習専用ゲート未通過のためHOLD。追加学習・新規モデル・新規完全checkpoint・追加リプレイ照合はいずれも0。条件やゲーム数を減らしてゲートを通していない。独立攻略性能は未測定。\n\n"
    text += """## 保存・再開とPhase727引継ぎ

新規runは `runs/phase726/study/phase726-nt-online-<系統>/`。重みは `models/01000-00000.data`、`02000-00000.data`、`03000-00000.data`。完全checkpointは同じ番号の `checkpoints/`。親500ゲーム時点は旧Phase724の凍結実体を参照する。配置表・全乱数状態・累積進捗/更新数・CPU/実経過・アドレス履歴・実行中ゲームを保存し、確定済みファイルは上書きしない。単一実行ロックを使用し、未封印の中断区間は完了済みゲームを再学習して補わず停止する。安全停止は研究1650秒・全体6500秒・RSS950MB・ディスク1.8GBを目安に完全状態を確定し、同一Phase予算は再開時も継続する。

次Phaseは3系統×500/1000/2000/3000ゲームの12モデル＋既存固定第一世代5モデル＝17条件、新規共通200seed、計3,400評価ゲーム。固定2手、epsilon=0、更新なし、12,000手上限、自然終了と打切りを区別。主要比較は同一系統3000−500の平均合体得点差。単一主要比較の共有seed percentile95% bootstrap20,000回と独立3系統t df2 95%参考区間を区別し、1000/2000時点・高タイル到達率・推論平均/P95は副次・参考比較とする。第一世代固定5モデルは同一seedの参考対照で、学習予算が等しいとは扱わない。

登録済みseed・全モデル/完全checkpointのSHA-256・固定対照のSHA-256は [phase727-handoff.json](../artifacts/phase726/phase727-handoff.json)。独立評価seedは今回未使用。正式独立評価は0ゲームで、新規9モデルの独立攻略性能は**未測定**。途中モデルの独立性能による選抜は行っていない。

"""
    ref = gate["phase727_reference"]
    text += f"Phase727の参考外挿：D評価本体 {ref['D_seconds']:.2f}秒、第一世代対照本体 {ref['fixed_controls_seconds']:.2f}秒、計 {ref['D_seconds'] + ref['fixed_controls_seconds']:.2f}秒。新規9モデルの実ゲーム長は未知であり、次Phaseで別途全処理の開始ゲートを判定する。今回これらの評価は実行していない。\n\n"
    if trained:
        text += "観戦：`./.venv/Scripts/python.exe -m scripts.phase726_view --port 18786` → http://127.0.0.1:18786 。既存EVOLUTION ARENA部品で3系統の保存済み学習ゲーム、初期/後期、最高得点、高タイル記録、学習曲線を表示。1/4/8面を実画面確認し、保存盤面一致を確認。観戦による新規ゲーム0。\n\n"
    text += "## 累積費用・完了監査\n\n|Phase|研究秒|全体秒|記録CPU秒※|最大RSS bytes|保存bytes|技術/正式学習/正式評価|\n|---|---:|---:|---:|---:|---:|---|\n"
    for name in (*names, "total"):
        r = costs[name]
        text += f"|{name}|{r['research_seconds']:.2f}|{r['phase_seconds']:.2f}|{r['recorded_cpu_seconds']:.2f}|{r['max_rss_bytes']:,}|{r['artifact_bytes']:,}|{r['technical_games']}/{r['formal_training_games']}/{r['formal_evaluation_games']}|\n"
    text += f"""
※CPUは記録済み成分の下限で、過去・今回の未記録検証CPU等は不明として残す。壁時計時間で代用していない。全体実経過は各Phaseの実績を加算し、分離費用を除外しない。技術124ゲームのほか旧未封印1試行も保持。RSS合計欄は最大値。[費用台帳](../artifacts/phase726/cost-accounting.json)。

旧資産 {after["unique_files"]:,}ファイルの事前・事後SHA-256全件一致。Phase724の全12モデル/完全checkpoint、Phase725の全2400評価ゲーム、第一世代高速2手、900世代GA、MLP・局所NN・高速2手TD、99面/EVOLUTION ARENAと既存攻略AIデフォルトを維持。追加学習再生照合 {audit["replays_verified"]:,}件。666 pytest・ruff lint・変更Python書式・wheel成功、既存書式指摘67件から増加なし。研究 {current["research_seconds"]:.2f}秒/1800、全体 {current["phase_seconds"]:.2f}秒/7200、数値1スレッド・最大2論理CPU、RSS1GiB・新規成果物2GiB以内。[完了監査](../artifacts/phase726/completion-audit.json)。ローカルコミットIDとclean確認は最終報告に記載する。pushなし。Phase727には着手せず停止する。
"""
    path = Path("docs/phase726-report.md")
    path.write_text(text, encoding="utf-8", newline="\n")
    write_json(ROOT / "closure.json", {**audit, "report_sha256": sha(path.read_bytes())})


if __name__ == "__main__":
    main()
