"""Seal the fixed continuation, evaluation or registered handoff, and costs."""
# ruff: noqa: E501 -- report tables.

from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase731_guard import BASE, ROOT, RUN, phase_seconds, research_seconds


def ci(values):
    return "[" + ", ".join(f"{v:.2f}" for v in values) + "]"


def main():
    gate = read(ROOT / "budget-gate.json")
    before, after = [read(ROOT / f"protection-{s}.json") for s in ("before", "after")]
    assert before == after and after["unchanged"]
    assert read(ROOT / "tests.json")["tests"] == 666
    quality = next(
        read(p)
        for p in sorted(ROOT.glob("quality*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if "source_sha256" in read(p)
    )
    assert all(sha(Path(p).read_bytes()) == d for p, d in quality["source_sha256"].items())
    resources = {p.stem: read(p) for p in ROOT.glob("*-resources.json")}
    resumed = read(ROOT / "resume-accounting.json")
    assert (
        sha((ROOT / "closure-resources.json").read_bytes())
        == resumed["original_closure_resource_sha256"]
    )
    assert sha((RUN / "closure.txt").read_bytes()) == resumed["original_closure_log_sha256"]
    assert all(not r["stop_reason"] for r in resources.values())
    assert all(
        not r["returncode"]
        for n, r in resources.items()
        if not n.startswith(("view", "quality", "model-audit")) and n != "closure-resources"
    )
    assert all((ROOT / f"{p.stem}-resources.json").exists() for p in RUN.glob("research-*.started"))
    training = read(ROOT / "results.json") if gate["passed"] else None
    evaluation = read(ROOT / "evaluation-results.json") if gate["mode"] == "I" else None
    stability = {}
    if training:
        assert training["training_games"] == training["replays_verified"] == 4500
        plan = read(ROOT / "evaluation-plan.json")
        assert len(plan["models"]) == 12 and len(plan["evaluation_seeds"]) == 200
        frozen = read(ROOT / "frozen-model-audit.json")
        assert len(frozen["models"]) == 12 and frozen["complete_restore"]
        for name in training["training"]:
            folder = RUN / "study" / name
            blocks = [r for _, r in Store(folder / "stability").iter_records()]
            assert len(blocks) == 15 and blocks[-1]["games"] == 5000
            assert not read(folder / "checkpoints/05000-00000.data")["stability_state"]["stopped"]
            stability[name] = blocks
        if (ROOT / "stability-summary.json").exists():
            assert read(ROOT / "stability-summary.json") == stability
        else:
            write_json(ROOT / "stability-summary.json", stability)
    if evaluation:
        assert evaluation["replays_verified"] == 2400 and evaluation["common_start_boards"] == 200
        assert read(ROOT / "view-audit.json")["models"] == 12
    elif training:
        handoff = read(ROOT / "phase732-handoff.json")
        assert handoff["models"] == plan["models"] and not (RUN / "evaluation").exists()
    else:
        assert not (RUN / "study").exists() and not (RUN / "evaluation").exists()
    cpu = (
        sum(r["incremental_cpu_seconds"] for r in training["training"].values()) if training else 0
    )
    if evaluation:
        cpu += (
            Store(RUN / "clock").load()[-1][1]["cpu_seconds"] + evaluation["analysis_cpu_seconds"]
        )
    current = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "excluded_inactive_seconds": resumed["excluded_inactive_seconds"],
        "recorded_cpu_seconds": cpu,
        "cpu_scope": "Training intervals; evaluation and evaluation analysis if executed; unrecorded validation/analysis CPU remains unknown",
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources.values()),
        "artifact_bytes": sum(
            p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file()
        ),
        "technical_games": 0,
        "formal_training_games": 4500 if training else 0,
        "formal_evaluation_games": 2400 if evaluation else 0,
    }
    costs = read("artifacts/phase730/cost-accounting.json")
    costs.pop("total")
    terminal = read("runs/phase730/terminal-proof.json")
    for key in ("phase_seconds", "artifact_bytes"):
        costs["phase730"][key] = terminal[key]
    costs["phase731"] = current
    costs["total"] = {
        k: sum(r[k] for r in costs.values())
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
        cpu_is_recorded_component_lower_bound=True,
        discarded_prior_unsealed_attempts=1,
        technical_partial_resume_pairs=2,
        max_rss_bytes=max(r["max_rss_bytes"] for n, r in costs.items() if n != "total"),
    )
    write_json(ROOT / "cost-accounting.json", costs)
    audit = {
        "baseline": BASE,
        "status": "COMPLETE" if training else "HOLD",
        "mode": gate["mode"],
        **current,
        "old_assets": after,
        "tests": 666,
        "new_models": 6 if training else 0,
        "final_complete_checkpoints": 3 if training else 0,
        "replays_verified": (4500 if training else 0) + (2400 if evaluation else 0),
        "all_research_intervals_sealed": True,
        "source_quality_verified": True,
        "push_performed": False,
        "phase732_started": False,
        "preliminary_validation_failures": [n for n, r in resources.items() if r["returncode"]],
    }
    assert current["research_seconds"] < 1800 and current["phase_seconds"] < 7200
    assert current["max_rss_bytes"] < 1024**3 and current["artifact_bytes"] < 2 * 1024**3
    write_json(ROOT / "completion-audit.json", audit)
    text = f"""# Phase 7.31 — N-TupleオンラインTDの5,000ゲーム継続育成

基準 `{BASE}`。判定 **{audit["status"]}**、実行方式 **{gate["mode"]}**。Phase729のA0/A1/A2完全checkpointから新規runへ継続した。Bの重みは使用せず、既存1手経験収集・epsilon0.1・1手オンラインTDを維持した。17パターン、α0.1、各アドレス0.1×TD差÷17、合体得点÷1024、γ1、合法手・同点・終端・タイル出現処理を変更していない。仮想遷移は学習に含まない。初期化・学習率変更・クリッピング・高速化・途中選抜を行っていない。

正式結果確認前の[事前登録](../artifacts/phase731/registration.json)で、継続元ハッシュ、実装SHA、過去seedとの重複0、新規学習4,500seed、共通評価200seed、主要比較5000−3500、保存時点4000/5000、統計処理と停止基準を固定した。探索・サンプリング・Python・NumPy・Torch乱数を親から復元し、ゲーム内乱数は新規登録seedで独立開始した。評価seedを学習・技術試験には使用していない。

## 予算ゲート

学習CPU外挿{gate["training_cpu_forecast_seconds"]:.2f}秒、学習経過{gate["training_wall_forecast_seconds"]:.2f}秒、操作数{gate["forecast_operations"]:,}。過去実測の3倍にゲーム長増加係数2を掛けた。評価2400ゲーム{gate["evaluation2400_forecast_seconds"]:.2f}秒。保存・監視120秒、再生・統計240秒、安全停止150秒を確保した。学習単独の研究{gate["research_training_seconds"]:.2f}/1750秒・全体{gate["phase_training_seconds"]:.2f}/6900秒、学習＋評価の研究{gate["research_full_seconds"]:.2f}/1750秒・全体{gate["phase_full_seconds"]:.2f}/6900秒。事後ハッシュ{gate["postflight_hash_seconds"]:.2f}秒、テスト・ビルド・監査600秒。RSS750MB、成果物外挿（学習/全体）{gate["training_artifact_forecast_bytes"]:,}/{gate["full_artifact_forecast_bytes"]:,}bytes。[ゲート](../artifacts/phase731/budget-gate.json)。方式の分岐は正式学習前に固定した。

## 学習結果と安定性

学習時得点は独立攻略性能と区別する。すべて実ゲームのAfterstateと実TD更新の記録である。

|系統|追加ゲーム|平均学習得点|最大タイル|2048/4096/8192件|操作・更新数|CPU秒|経過秒|保存bytes|新規/数値変更アドレス|
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
"""
    if training:
        for name, r in training["training"].items():
            text += f"|{name}|1500|{r['mean_score']:.2f}|{r['maximum_tile']}|{r['arrivals']['2048']}/{r['arrivals']['4096']}/{r['arrivals']['8192']}（各1500）|{r['additional_steps']:,}|{r['incremental_cpu_seconds']:.2f}|{r['incremental_wall_seconds']:.2f}|{r['bytes']:,}|{r['new_addresses']:,}/{r['numerically_changed_addresses']:,}|\n"
        limits = read(ROOT / "registration.json")["stability"]
        text += f"\n4,096更新ごとの非重複区間で平均絶対予測値{limits['warn_mean_abs_value']:.4f}超・平均絶対TD誤差{limits['warn_mean_abs_TD']:.4f}超を警告（記録のみ）、300超・30超を停止とした。単発絶対予測値/TD差1000超、重み最大絶対値500超、非有限値も停止。従来の時間・RSS・容量・予測値上限を緩和していない。\n\n|系統|平均予測値（最初→最後）|平均絶対TD（最初→最後）|最大絶対予測値（全区間）|最終重み最大絶対値|警告累計|\n|---|---|---|---:|---:|---:|\n"
        for name, rows in stability.items():
            first, last = rows[0], rows[-1]
            text += f"|{name}|{first['mean_value']:.3f}→{last['mean_value']:.3f}|{first['mean_abs_TD']:.4f}→{last['mean_abs_TD']:.4f}|{max(r['max_abs_value'] for r in rows):.3f}|{last['weight_max_abs']:.3f}|{last['warnings_cumulative']}|\n"
        text += "\n全100ゲーム区間の予測値・TD誤差の分位点、重み分布・最大絶対値は[stability-summary.json](../artifacts/phase731/stability-summary.json)。非有限値・警告・停止なし。一方、平均予測値と平均絶対TD誤差は全系統で増加しており、閾値未到達だけで長期安定性が保証されたとは扱わない。警告の有無と性能改善は別に判断する。高タイル実遷移、訪問・更新対象・数値変更アドレス、推論時間、最大RSSは[学習集計](../artifacts/phase731/results.json)。更新対象参照数と異なるアドレス数を区別した。\n\n![学習曲線](../artifacts/phase731/learning-curves.png)\n\n4000/5000の6モデル・完全checkpointと全乱数状態、累積ゲーム・更新・CPUを保存した。最終5000完全checkpointは3件。保存先と全SHAは[evaluation-plan.json](../artifacts/phase731/evaluation-plan.json)、復元照合は[frozen-model-audit.json](../artifacts/phase731/frozen-model-audit.json)。各runは `runs/phase731/study/phase731-A-{0,1,2}/`。既存3500モデル・元runへの書込みはない。\n"
    if evaluation:
        text += "\n## 独立攻略性能\n\n全12モデル各200ゲーム、共通新規seed、固定2手Expectimax・epsilon0・更新なし・12000手上限。全初期盤面を照合した。\n\n|系統/累積ゲーム|平均|中央値|最高|最大タイル|2048|4096|8192|16384|平均操作|自然/打切り|推論ms平均/P95|探索節点|\n|---|---:|---:|---:|---:|---|---|---|---|---:|---|---|---:|\n"
        for r in evaluation["conditions"].values():
            m = r["model"]
            arrivals = "|".join(
                f"{r['arrivals'][str(t)]}/200 ({r['arrivals'][str(t)] / 2:.1f}%)"
                for t in (2048, 4096, 8192, 16384)
            )
            text += f"|{m['lineage']}/{m['training_games']}|{r['mean_score']:.2f}|{r['median_score']}|{r['best_score']}|{r['maximum_tile']}|{arrivals}|{r['mean_moves']:.2f}|{r['natural_ends']}/{r['step_caps']}|{r['mean_inference_ms']:.4f}/{r['p95_inference_ms']:.4f}|{r['nodes']:,}|\n"
        text += "\n## 対応差と95%区間\n\n共通200seedの対応を全モデル・3系統で維持し、20,000回bootstrapを実施した。共通seed区間は凍結3モデル群に条件付けた評価変動、独立3系統t(df2)区間は同じ評価seed集合を固定した小標本の参考値である。双方の不確実性を同時に包含する区間ではなく、3系統参考区間だけで共通seed側の不確実性を打ち消さない。600評価を600回の独立学習とは扱わない。単一主要比較5000−3500を維持し、副次比較は記述的・未調整。\n\n|比較|系統0差/seed95%|系統1差/seed95%|系統2差/seed95%|平均差|共通seed95%|3系統参考95%|\n|---|---|---|---|---:|---|---|\n"
        for key, c in evaluation["comparisons"].items():
            r = c["score"]
            cells = "|".join(
                f"{v:.2f} {ci(bounds)}"
                for v, bounds in zip(r["by_lineage"], r["per_lineage_seed95"], strict=True)
            )
            text += f"|{key}{'（主要）' if c['primary'] else ''}|{cells}|{r['mean']:.2f}|{ci(r['shared_seed95'])}|{ci(r['three_lineage_t95'])}|\n"
        text += (
            "\n|比較|タイル|到達率差pp|共通seed95% pp|3系統参考95% pp|\n|---|---:|---:|---|---|\n"
        )
        for key, c in evaluation["comparisons"].items():
            for tile, r in c["arrival_differences"].items():
                text += f"|{key}|{tile}|{100 * r['mean']:.3f}|{ci([100 * x for x in r['shared_seed95']])}|{ci([100 * x for x in r['three_lineage_t95']])}|\n"
        primary = evaluation["comparisons"]["5000-3500"]["score"]
        recommendation = (
            "全3系統の10,000ゲーム案を優先見積もり候補とする。"
            if primary["mean"] > 0 and primary["shared_seed95"][0] > 0
            else "改善確認は限定的であり、10,000ゲーム育成の優先度を自動的には上げない。次は保存済み記録から学習量当たりの改善幅・高タイル経験不足を診断し、選択的な高タイル経験や価値表現改善を別の計画として検討することを推奨する。今回は実装・診断ゲーム・追加実験を開始しない。"
        )
        gain_percent = 100 * primary["mean"] / evaluation["groups"]["3500"]["mean_score"]
        text += f"\n主要差は{primary['mean']:.2f}点（3,500時点比{gain_percent:.2f}%）。3系統とも点推定は正だが、各系統・3系統平均の共通seed区間は0を含む。3系統t参考区間が0を含まないこととは区別し、評価seedに対する不確実性が解消されたとはしない。\n\n|累積ゲーム|3系統平均得点|2048以上|4096以上|8192以上|16384以上|\n|---|---:|---|---|---|---|\n"
        for stage, group in evaluation["groups"].items():
            arrivals = "|".join(
                f"{group['arrivals'][str(t)]['count']}/600 ({100 * group['arrivals'][str(t)]['count'] / 600:.2f}%)"
                for t in (2048, 4096, 8192, 16384)
            )
            text += f"|{stage}|{group['mean_score']:.2f}|{arrivals}|\n"
        text += f"\n{recommendation} 独立3系統区間と系統別結果を併せて判断し、初到達と安定した到達率改善を区別する。少数到達は不確実性が大きく、0件やbootstrapの[0,0]を到達不可能・真の確率0の証拠としない。第一世代の追加評価は行っていない。全512/1024等の到達指標、保存済み実Afterstateの高タイル経験・訪問済みアドレス参照は[evaluation-results.json](../artifacts/phase731/evaluation-results.json)。到達直前/初到達/生存操作/以後の得点は[high-tiles.json](../artifacts/phase731/high-tiles.json)。関連のみで因果効果とはしない。\n\n![独立性能](../artifacts/phase731/performance.png)\n\n観戦: `.venv/Scripts/python -m scripts.phase731_view --port 18792` → http://127.0.0.1:18792 。同一系統・共通seedで3000/3500/4000/5000を比較し、1・4・8面と高タイル直前シークを実画面確認した。[画面監査](../artifacts/phase731/view-audit.json)。\n"
    elif training:
        text += "\n方式II：正式独立評価0ゲーム。独立攻略性能、5000−3500対応差・区間、到達率改善は未測定。Phase732用の全12モデルSHA・共通200seed・評価仕様・主要比較を[引継ぎ](../artifacts/phase731/phase732-handoff.json)に凍結した。次は別途承認されたPhase732評価を優先する。\n"
    else:
        text += "\nHOLD：正式学習・評価とも0ゲーム。条件や規模を削減して通していない。性能・対応差は未測定。\n"
    if training:
        cpu_train = sum(r["incremental_cpu_seconds"] for r in training["training"].values())
        wall_train = sum(r["incremental_wall_seconds"] for r in training["training"].values())
        size_train = sum(r["bytes"] for r in training["training"].values())
        factor = 15000 / 4500 * 2
        future = {
            "additional_games": 15000,
            "growth_factor": 2,
            "training_cpu_seconds": cpu_train * factor,
            "training_wall_seconds": wall_train * factor,
            "training_artifact_bytes": int(size_train * factor),
            "not_authorized_or_started": True,
        }
        future.update(
            training_plus_registered_reserves_seconds=future["training_wall_seconds"] + 510,
            artifact_limit_bytes=2 * 1024**3,
            proposed_separate_training_phases=[
                {"start": 5000, "finish": 7500, "games_all_three": 7500},
                {"start": 7500, "finish": 10000, "games_all_three": 7500},
            ],
            evaluation_in_separate_phase=True,
        )
        write_json(ROOT / "future10000-estimate.json", future)
        text += f"\n学習観戦: `.venv/Scripts/python -m scripts.phase731_training_view --port 18791` → http://127.0.0.1:18791 。学習時記録と独立評価を区別する。10,000ゲームまで全3系統をさらに計15,000ゲーム育成する単独学習費用は、今回実測にゲーム長増加係数2を掛けCPU{future['training_cpu_seconds']:.2f}秒、経過{future['training_wall_seconds']:.2f}秒、保存{future['training_artifact_bytes']:,}bytes。今回と同じ研究予備510秒を加えると{future['training_plus_registered_reserves_seconds']:.2f}秒となり開始ゲート1750秒を超え、容量も2GiBを超える。現予算のまま一括実行する案は通らない。実施する場合の候補は全3系統5000→7500、7500→10000の2学習Phase（各計7500ゲーム、上記費用の約半分）と別の独立評価Phaseである。ハッシュ・監査は別途必要で、各回に再外挿・ゲート判定・承認を要する。過去資産を削除して通さない。今回の見積もりは実行の承認ではない。\n"
    total = costs["total"]
    text += f"""
## 完了監査と累積費用

今回研究{current["research_seconds"]:.2f}/1800秒、全体{current["phase_seconds"]:.2f}/7200秒、記録CPU{cpu:.2f}秒、最大RSS{current["max_rss_bytes"]:,}bytes、新規成果物{current["artifact_bytes"]:,}bytes。2論理CPU以内。Phase723以降の累積は研究{total["research_seconds"]:.2f}秒・全体{total["phase_seconds"]:.2f}秒・記録CPU{total["recorded_cpu_seconds"]:.2f}秒。未記録CPUは不明のままで、記録合計は下限。[費用台帳](../artifacts/phase731/cost-accounting.json)。過去技術試験136ゲーム・未封印1試行・部分再開2組を正式実験と区別して保持した。

旧資産{after["unique_files"]:,}ファイルの事前・事後SHA-256一致。全正式学習{audit["formal_training_games"]}・評価{audit["formal_evaluation_games"]}ゲームの操作・出現・得点・終状態を再生照合した。666pytest、ruff lint、変更Python書式、wheel成功。既存書式指摘67件は増加なし。旧AI・モデル・完全checkpoint・学習/評価記録・99面アリーナ・EVOLUTION ARENA・デフォルト設定を維持した。[完了監査](../artifacts/phase731/completion-audit.json)。最終コミット後のID・clean・累積時間/保存量は `runs/phase731/terminal-proof.json` に保存する。

利用制限による中断後、既存の事後ハッシュ照合は正常完了済みと確認した。最終集計だけが合計行のRSS参照エラーで停止しており、失敗ログを保持して修正した。元のsession開始時刻・研究累積費用・背景処理・失敗した監査費用を引き継ぎ、処理が存在しなかった中断期間{resumed["excluded_inactive_seconds"]:.2f}秒のみ別記した。再開境界は最初の確認時刻より300秒前を保守的に課金し、処理時間を除外していない。[再開会計](../artifacts/phase731/resume-accounting.json)。学習・評価・再生照合・666テストを再実行せず、変更した監査ソースのlint・書式・wheel・SHA一致を確認した。

残課題は独立3系統による再現性の不確実性、高タイル経験不足、将来のゲーム長・容量増加である。B修正、追加方式研究、追加学習・追加評価・選抜・pushは実施せず、Phase731で停止する。次フェーズは自動開始しない。
"""
    report = Path("docs/phase731-report.md")
    report.write_text(text, encoding="utf8", newline="\n")
    write_json(ROOT / "closure.json", {**audit, "report_sha256": sha(report.read_bytes())})


if __name__ == "__main__":
    main()
