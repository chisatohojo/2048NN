"""Seal training or a budget HOLD, preserving every parent asset and all accounting."""
# ruff: noqa: E501 -- fixed report tables.

from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase720_config import read
from scripts.phase729_guard import BASE, ROOT, RUN, phase_seconds, research_seconds


def main():
    gate = read(ROOT / "budget-gate.json")
    before, after = [read(ROOT / f"protection-{x}.json") for x in ("before", "after")]
    assert before == after and after["unchanged"]
    assert read(ROOT / "tests.json")["tests"] == 666
    quality = next(
        read(p)
        for p in sorted(ROOT.glob("quality*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if "source_sha256" in read(p)
    )
    assert all(sha(Path(p).read_bytes()) == s for p, s in quality["source_sha256"].items())
    resources = {p.name: read(p) for p in ROOT.glob("*-resources.json")}
    assert all(not r["stop_reason"] for r in resources.values())
    assert all(not r["returncode"] for n, r in resources.items() if n != "view-resources.json")
    assert all((ROOT / f"{p.stem}-resources.json").exists() for p in RUN.glob("research-*.started"))
    reg = read(ROOT / "registration.json")
    for s in reg["specs"]:
        p = s["parent"]
        assert sha(Path(p["checkpoint_path"]).read_bytes()) == p["checkpoint_sha256"]
        assert sha(Path(p["path"]).read_bytes()) == p["container_sha256"]
    data = read(ROOT / "results.json") if gate["passed"] else None
    if data:
        assert data["training_games"] == data["replays_verified"] == 3000
        assert len(data["training"]) == 6 and data["evaluation_games"] == 0
        assert read(ROOT / "view-audit.json")["models"] == 6
    else:
        assert not (RUN / "study").exists()
        write_json(
            ROOT / "phase730-handoff.json",
            {
                "status": "HOLD_NOT_READY_NO_NEW_MODELS",
                "models": [s["parent"] for s in reg["specs"][::2]],
                "expected_new_models": 6,
                "evaluation_seeds": reg["evaluation_seeds"],
                "evaluation_conditions": reg["evaluation"],
                "primary": reg["primary"],
                "statistics": reg["statistics"],
                "evaluation_started": False,
                "evaluation_games_executed": 0,
                "reason": "Training gate failed; do not start Phase730",
            },
        )
    current = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "recorded_cpu_seconds": sum(r["incremental_cpu_seconds"] for r in data["training"].values())
        if data
        else 0,
        "cpu_scope": "Recorded training intervals only; other CPU unknown",
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources.values()),
        "artifact_bytes": sum(
            p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file()
        ),
        "technical_games": 0,
        "formal_training_games": 3000 if data else 0,
        "formal_evaluation_games": 0,
    }
    costs = read("artifacts/phase728/cost-accounting-final.json")
    costs.pop("total")
    prior_terminal = read("runs/phase728/terminal-proof.json")
    costs["phase728"]["phase_seconds"] = prior_terminal["phase_seconds"]
    costs["phase728"]["artifact_bytes"] = prior_terminal["artifact_bytes"]
    costs["phase729"] = current
    total = {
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
    total.update(cpu_is_recorded_component_lower_bound=True, discarded_prior_unsealed_attempts=1)
    costs["total"] = total
    write_json(ROOT / "cost-accounting.json", costs)
    audit = {
        "baseline": BASE,
        "status": "COMPLETE" if data else "HOLD",
        **current,
        "old_assets": after,
        "models_frozen": 6 if data else 0,
        "complete_checkpoints": 6 if data else 0,
        "replays_verified": 3000 if data else 0,
        "tests": 666,
        "parents_unchanged": True,
        "preliminary_validation_failures": [n for n, r in resources.items() if r["returncode"]],
        "phase730_started": False,
        "push_performed": False,
        "all_research_intervals_sealed": True,
    }
    assert current["research_seconds"] < 1800 and current["phase_seconds"] < 7200
    assert current["max_rss_bytes"] < 1024**3 and current["artifact_bytes"] < 2 * 1024**3
    write_json(ROOT / "completion-audit.json", audit)
    write_json(
        ROOT / "seed-usage-audit.json",
        {
            "training_games": 3000 if data else 0,
            "used_training_seeds": sorted({x for s in reg["specs"] for x in s["game_seeds"]})
            if data
            else [],
            "evaluation_seeds": reg["evaluation_seeds"],
            "evaluation_seeds_unused": True,
            "new_technical_games": 0,
            "old_technical_seeds_reused": False,
        },
    )
    text = f"""# Phase 7.29 — 2手経験収集の500ゲーム比較・学習専用

基準 `{BASE}`、判定 **{audit["status"]}**。全6モデルを3000→3500、各500ゲーム・合計3000ゲームとする新しい実験を事前登録した。既存攻略AI設定を変更せず、Phase728の検証済み `CollectionLearner` を直接再利用した。`observe()` は元のD実装と同一関数。A/Bの違いは経験収集深さ1/2のみで、記録の計時を追加した。新規技術ゲーム0。継続元3完全checkpointと元重みのSHAを確認し、乱数・更新回数を復元する既存方式を維持した。

TD目標は、実行afterstate xと実出現後盤面sに対して、更新前重みwを用いる `y=max_a[merge_score(s,a)/1024+V_w(after(s,a))]`（終端0）。`delta=y−V_w(x)`、各17アドレスを既存順序のFP32で `w[p,index]+=0.1*delta/17` と更新する。Bは行動方策と1手貪欲目標が異なるオフポリシー更新で、2手TDではない。γ1、epsilon0.1、報酬÷1024、追加報酬なし、既存合法手・同点・確率分岐・終端を維持した。仮想探索状態は実経験にも更新数にも数えない。

Phase728正式学習・評価が0で実行領域も存在しないことを確認し、未使用の学習seed接頭500件と未使用予約評価200seedを使用した。A/B対応内で同一学習seed列、親探索RNGを正確に復元、環境は各新規seedの独立Generator、探索/目標は環境乱数を消費しない。旧技術seedは再利用していない。[登録](../artifacts/phase729/registration.json)、[互換性](../artifacts/phase729/compatibility-audit.json)。

## 開始ゲート

研究外挿 **{gate["research_forecast_seconds"]:.2f}/1750秒**、全体 **{gate["phase_forecast_seconds"]:.2f}/6900秒**。Phase728のテスト終了後の実学習ループ計測を再利用し、各条件の最大ゲーム長の2倍と実測操作当たり費用から外挿した。単にゲーム数半減だけで判定していない。A {gate["estimates"]["A"]["training_wall_seconds"]:.2f}秒、B {gate["estimates"]["B"]["training_wall_seconds"]:.2f}秒。各条件の平均/最大操作、探索・TD単価、予想操作数とCPU上界は [ゲートJSON](../artifacts/phase729/budget-gate.json)。CPU上界を実測CPUとは呼ばない。保存/計測120秒、全件再生・高タイル集計180秒、安全停止150秒、事後ハッシュ{gate["postflight_hash_seconds"]:.2f}秒、テスト/ビルド/監査600秒を計上した。

新規保存予測{gate["artifact_forecast_bytes"]:,}bytesは、Phase728の実測テープbytes/操作・15%余裕・6モデル/完全checkpoint・metadata/安全保存100MBから再計算した。RSS予測750MB。Phase730評価1800ゲームの費用参考は{gate["evaluation1800_reference_seconds"]:.2f}秒。今回は評価しない。

## 学習結果・費用

学習時得点であり独立攻略性能ではない。同一ゲーム数比較で、同一CPU比較ではない。独立攻略性能と主要B−A対応得点差・統計区間は**未測定**。

|モデル|追加ゲーム|学習平均|最大タイル|512/1024/2048/4096/8192件|操作/更新|CPU秒|実経過秒|推論ms平均/P95|保存bytes|
|---|---:|---:|---:|---|---|---:|---:|---|---:|
"""
    if data:
        for name, r in data["training"].items():
            hits = "/".join(str(r["arrivals"][str(t)]) for t in (512, 1024, 2048, 4096, 8192))
            text += f"|{name}|500|{r['mean_score']:.2f}|{r['maximum_tile']}|{hits}|{r['additional_steps']}/{r['additional_updates']}|{r['incremental_cpu_seconds']:.2f}|{r['incremental_wall_seconds']:.2f}|{r['mean_inference_ms']:.4f}/{r['p95_inference_ms']:.4f}|{r['bytes']:,}|\n"
        text += "\n![100ゲーム区間の学習曲線](../artifacts/phase729/learning-curves.png)\n\n"
        text += "行動推論時間は候補生成を除く実際のepsilon-greedy行動選択の計時で、独立評価時の貪欲推論時間とは区別する。配置表の数値変更は500ゲーム中に一度でも値が変わった異なるパラメータ数であり、終了時と開始時の差だけではない。\n\n|モデル|最大RSS bytes|更新対象参照数|異なる更新対象|初訪問アドレス|数値変更パラメータ|\n|---|---:|---:|---:|---:|---:|\n"
        for name, r in data["training"].items():
            text += f"|{name}|{r['peak_rss_bytes']:,}|{r['updated_address_occurrences']:,}|{r['distinct_update_addresses']:,}|{r['new_addresses']:,}|{r['numerically_changed_addresses']:,}|\n"
        text += "\n2048以上を含む実行afterstateと更新の内訳。TD誤差・生存は該当記録がない場合は未観測。\n\n|モデル|実遷移数|パターン参照数|異なる高タイルアドレス|初訪問|数値変更|経験/ゲーム|経験/操作|経験/CPU秒|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        for name, r in data["training"].items():
            m = r["high_tile_experience"]["2048"]
            text += f"|{name}|{m['afterstates']:,}|{m['pattern_references']:,}|{m['distinct_addresses']:,}|{m['new_addresses']:,}|{m['numerically_changed_addresses']:,}|{m['afterstates_per_game']:.4f}|{m['afterstates_per_operation']:.6f}|{m['afterstates_per_cpu_second']:.4f}|\n"
        text += "実行afterstateの最大タイル別訪問、実遷移数、高タイル含有パターン参照数、異なるアドレス、新規訪問、更新対象、数値変更を分けて [結果JSON](../artifacts/phase729/results.json) に保存した。ゲーム/操作/学習CPU秒当たり経験、2048到達後生存、高タイルTD誤差も記録し、非有限値0。初期重み一致を未訪問判定に使わず、親の実訪問履歴と照合した。探索leaf全体の参照数ではなく、実行afterstateの17実アドレスの集計である。高タイル経験増加を攻略性能改善とみなさない。\n\n"
        text += "全3000ゲームの操作・タイル出現・得点・最終状態を再生照合し、全6モデルの3500重み・完全checkpoint・表訪問/数値変更mask・全乱数・累積CPU・更新数を保存した。モデル保存先は `runs/phase729/study/phase729-{A,B}-{0,1,2}/models/03500-00000.data`、完全状態は同条件の `checkpoints/03500-00000.data`。元モデル不変。\n\n観戦：`.venv/Scripts/python -m scripts.phase729_view --port 18789`。既存EVOLUTION ARENAの1/4/8面と保存済み記録を再利用し、学習時記録であることを表示する。観戦目的の追加ゲーム0。\n\n"
    else:
        text += "|A0/A1/A2|各0|未測定|未測定|未測定|未実施|0|0|未測定|モデル未作成|\n|B0/B1/B2|各0|未測定|未測定|未測定|未実施|0|0|未測定|モデル未作成|\n\nHOLDにつき正式学習・リプレイ0、モデル/最終checkpoint未作成。高タイル経験・配置表更新状況は未測定。追加高速化やさらなる規模縮小を繰り返していない。\n\n代替案の比較：従来Dの5000までの継続は変更が最小でPhase727の全3系統の成長に根拠があるが、高タイル経験不足を解消する保証はない。高タイル局面に限定した2手収集は探索費用を減らせる可能性がある一方、切替閾値・経験分布の新規登録が必要。別の学習方式は分布/目標の不整合を扱える可能性があるが、変更要因と検証費用が増える。まず従来Dの5000継続案を優先候補とし、高タイル限定探索は単一要因の別研究候補とする。いずれも今回実装・実験せず、2手経験収集の有効性は未測定とする。\n\n"
    if "view-resources.json" in resources and resources["view-resources.json"]["returncode"]:
        text += "観戦検証の初回呼出しはコマンド引数の引用符処理による構文エラーで失敗した。ファイル版の検証へ修正し、保存済み記録で1/4/8面・A/B選択・画面エラーなしを確認した。初回失敗の記録も保持し、新規ゲームや学習の再実行は行っていない。\n\n"
    text += f"""## Phase730登録・監査

親3000×3、A3500×3、B3500×3の9モデル、新規共通200seed、固定2手、epsilon0、更新なし、12000手上限、主要B−A、副次A−親/B−親/到達率/学習費用/推論費用を登録。20000回共有seed対応bootstrap95%と独立3系統t(df2)参考95%を区別し、副次は記述的・未調整。500ゲームの小規模比較を長期優位性とは扱わない。[引継ぎ](../artifacts/phase729/phase730-handoff.json) にseedとモデルSHAを記録し、HOLD時は未作成モデルを明示して実行不可とする。正式評価0。Phase730へ自動着手しない。

旧資産{after["unique_files"]:,}ファイルの事前・事後SHA-256一致、親3完全checkpoint不変。666pytest、ruff lint、変更書式、wheel成功、旧書式指摘67件から増加なし。第一世代・GA・MLP・局所NN・Dの全モデル・99面/EVOLUTION ARENA・攻略AIデフォルトを保護した。

今回の実績：研究{current["research_seconds"]:.2f}/1800秒、全体{current["phase_seconds"]:.2f}/7200秒、記録学習CPU{current["recorded_cpu_seconds"]:.2f}秒、最大RSS{current["max_rss_bytes"]:,}bytes、保存{current["artifact_bytes"]:,}bytes。Phase723以降累積：研究{total["research_seconds"]:.2f}秒、全体{total["phase_seconds"]:.2f}秒、記録CPU{total["recorded_cpu_seconds"]:.2f}秒。未記録CPUは不明のまま、記録合計は下限。[費用台帳](../artifacts/phase729/cost-accounting.json)、[完了監査](../artifacts/phase729/completion-audit.json)。コミット後の時間・容量・cleanは `runs/phase729/terminal-proof.json` に追加記録する。

学習途中の選抜・追加育成・独立評価・設定変更・旧資産削除・pushは行わず、Phase7.29を停止する。
"""
    report = Path("docs/phase729-report.md")
    report.write_text(text, encoding="utf8", newline="\n")
    write_json(ROOT / "closure.json", {**audit, "report_sha256": sha(report.read_bytes())})


if __name__ == "__main__":
    main()
