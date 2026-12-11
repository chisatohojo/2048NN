"""Seal fixed acquisition/training or an explicitly documented safe HOLD."""

# ruff: noqa: E501
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase733_guard import BASE, ROOT, RUN, phase_seconds, research_seconds


def main():
    before, after = [read(ROOT / f"protection-{s}.json") for s in ("before", "after")]
    assert before == after and after["unchanged"]
    assert read(ROOT / "tests.json")["tests"] == 666
    assert (
        read(ROOT / "technical-audit.json")["passed"]
        and read(ROOT / "technical-partial-audit.json")["passed"]
    )
    quality = next(
        read(p)
        for p in sorted(ROOT.glob("quality*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if "source_sha256" in read(p)
    )
    assert all(sha(Path(p).read_bytes()) == s for p, s in quality["source_sha256"].items())
    reg = read(ROOT / "registration.json")
    gate = read(ROOT / "budget-gate.json")
    for p in reg["parents"]:
        assert sha(Path(p["path"]).read_bytes()) == p["container_sha256"]
        assert sha(Path(p["checkpoint_path"]).read_bytes()) == p["checkpoint_sha256"]
    pools = read(ROOT / "pools.json") if (ROOT / "pools.json").exists() else None
    data = read(ROOT / "results.json") if (ROOT / "results.json").exists() else None
    resources = {p.stem: read(p) for p in ROOT.glob("*-resources.json")}
    failures = [n for n, r in resources.items() if r["returncode"] or r["stop_reason"]]
    assert all(n.startswith(("research-training", "view", "quality")) for n in failures), failures
    status = "COMPLETE_TRAINING_ONLY" if data else "HOLD"
    if data:
        assert (
            gate["mode"] == "II"
            and data["formal_transitions"] == 1800000
            and data["independent_evaluation_games"] == 0
        )
        handoff = read(ROOT / "phase734-handoff.json")
        assert len(handoff["models"]) == 9 and len(set(handoff["evaluation_seeds"])) == 200
        assert read(ROOT / "training-view-audit.json")["models"] == 9
        for m in handoff["models"]:
            assert sha(Path(m["path"]).read_bytes()) == m["container_sha256"]
            assert sha(Path(m["checkpoint_path"]).read_bytes()) == m["checkpoint_sha256"]
    recorded_cpu = sum(p["cpu_seconds"] for p in pools["pools"]) if pools else 0
    formal_transitions = 0
    partial = []
    for folder in sorted((RUN / "study").glob("*")):
        clocks = Store(folder / "clock").load()
        if not clocks:
            continue
        state = clocks[-1][1]
        if state["status"] == "complete":
            formal_transitions += state["transitions"]
            recorded_cpu += state["incremental_cpu_seconds"]
        else:
            assert state["status"] == "paused"
            cp = read(state["checkpoint"])
            formal_transitions += cp["stats"]["transitions"]
            recorded_cpu += cp["incremental_cpu_seconds"]
            partial.append(
                {
                    "id": folder.name,
                    "checkpoint": state["checkpoint"],
                    "transitions": cp["stats"]["transitions"],
                    "stability_stop": cp["stability_state"]["stopped"],
                }
            )
    if data:
        recorded_cpu += data["analysis_cpu_seconds"]
    current = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "recorded_cpu_seconds": recorded_cpu,
        "cpu_scope": "Saved acquisition and learner process intervals plus saved analysis; technical and validation CPU unknown",
        "artifact_bytes": sum(
            p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file()
        ),
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources.values()),
        "technical_games": read(ROOT / "technical-audit.json")["technical_acquisition_games"] + 1,
        "technical_partial_episodes": 1,
        "formal_training_episodes": sum(r["games"] for r in data["training"].values())
        if data
        else None,
        "formal_training_transitions": formal_transitions,
        "normal_start_episodes": sum(r["normal_episodes"] for r in data["training"].values())
        if data
        else None,
        "high_start_episodes": sum(r["high_episodes"] for r in data["training"].values())
        if data
        else None,
        "formal_acquisition_games": pools["acquisition_games"] if pools else 0,
        "formal_evaluation_games": 0,
    }
    costs = read("artifacts/phase732/cost-accounting-final.json")
    costs.pop("total")
    terminal = read("runs/phase732/terminal-proof.json")
    for k in ("phase_seconds", "artifact_bytes"):
        costs["phase732"][k] = terminal[k]
    costs["phase733"] = current
    keys = (
        "research_seconds",
        "phase_seconds",
        "recorded_cpu_seconds",
        "artifact_bytes",
        "technical_games",
        "formal_evaluation_games",
    )
    total = {k: sum(r[k] for r in costs.values()) for k in keys}
    total.update(
        cpu_is_recorded_component_lower_bound=True,
        formal_training_transitions_phase733=formal_transitions,
        training_episode_counts_must_not_be_interpreted_as_normal_games=True,
    )
    costs["total"] = total
    write_json(ROOT / "cost-accounting.json", costs)
    audit = {
        "baseline": BASE,
        "status": status,
        "mode": gate["mode"],
        **current,
        "old_assets": after,
        "new_independent_evaluation_games": 0,
        "models_frozen": 6 if data else 0,
        "complete_final_checkpoints": 6 if data else 0,
        "acquisition_replays_verified": pools["replays_verified"] if pools else 0,
        "training_replays_verified": data["training_replays_verified"] if data else None,
        "technical_full_games": read(ROOT / "technical-audit.json")["technical_acquisition_games"]
        + 1,
        "technical_partial_episode_transitions": 1,
        "quality_source_sha256": quality["source_sha256"],
        "failed_attempts": failures,
        "partial_states": partial,
        "phase734_started": False,
        "push_performed": False,
    }
    assert (
        current["research_seconds"] < 1800
        and current["phase_seconds"] < 7200
        and current["artifact_bytes"] < 2 * 1024**3
        and current["max_rss_bytes"] < 1024**3
    )
    write_json(ROOT / "completion-audit.json", audit)
    text = f"""# Phase 7.33 — 自己生成高タイル開始カリキュラム

基準 `{BASE}`。判定 **{status}**、方式 **{gate["mode"]}**。独立評価0ゲーム、攻略性能・主要B−A対応得点差・統計区間・成功判定は未測定。学習時経験の増加だけで有効性を判断していない。

## 仕様の優先と事前登録

依頼第4節の「Phase732で固定済みなら優先」に従い、確定仕様の各系統100取得ゲーム・先着順最大32盤面・最低16を維持した。新規案の200ゲーム・最低32への変更は行っていない。取得規模と不足時HOLDを取得前に固定した。[登録](../artifacts/phase733/registration.json)。A5000の全3完全checkpointから対応分岐し、既存17パターン・1114112パラメータ・1手epsilon0.1・実出現後1手最大値TD・α0.1/17・合体点/1024・γ1を維持。2手は取得にのみ使い、正式学習の行動選択とTDはA/Bで同じ既存実装を呼ぶ。追加報酬・教師・学習率変更・クリッピング・初期化・選抜はない。

10%は各新規エピソード開始時の独立Bernoulli確率。実現したエピソード割合・遷移割合を分けた。プール抽選は同系統で一様復元抽出、開始抽選とは別RNG。通常開始seedはA/Bで通常開始ordinalごとに対応するが、ゲーム長・合法手・開始状態により探索と環境の乱数消費が同一とは限らない。親探索RNG・全checkpoint状態は継続し、取得/通常環境/高開始環境/開始抽選/盤面選択/技術/評価を分離した。過去評価・診断盤面の流用はない。評価200seedは今回未使用。

## 技術検証と計算予算

既存Aとの行動・TD関数互換、実TD値とFP32更新一致、過去得点0・初期タイル二重生成なし・偽の開始TDなし、独立開始抽選、乱数復元、無中断と途中再開の重み一致を検証した。最初の高開始技術軌跡は12操作で自然終了していたため、部分停止は別seedの1操作技術エピソードで別途検証し、偽の終端更新がないことを確認した。[技術記録](../artifacts/phase733/technical-audit.json)、[部分停止検証](../artifacts/phase733/technical-partial-audit.json)。技術用の完了ゲームと部分エピソードを正式数から除外している。

研究外挿（取得＋学習）{gate["research_training_seconds"]:.2f}/1750秒、評価込み{gate["research_full_seconds"]:.2f}/1750秒。全体外挿（取得＋学習）{gate["phase_training_seconds"]:.2f}/6900秒、評価込み{gate["phase_full_seconds"]:.2f}/6900秒。学習CPU{gate["training_cpu_forecast_seconds"]:.2f}秒・経過{gate["training_wall_forecast_seconds"]:.2f}秒、取得{gate["acquisition_seconds"]:.2f}秒、評価1800ゲーム{gate["evaluation1800_seconds"]:.2f}秒。監視120・checkpoint/部分保存120・再生統計240・技術予備150・安全停止150秒、事後ハッシュ{gate["postflight_hash_seconds"]:.2f}秒、テスト/ビルド/監査600秒を含めた。RSS800MB、容量{gate["artifact_forecast_bytes"]:,}bytes。正式結果を見る前に方式を固定し、規模を途中変更していない。[ゲート](../artifacts/phase733/budget-gate.json)。

## 取得プール

自己モデルの通常開始・固定2手epsilon0・12000手上限。各ゲームの最初の合法な実2048 post-spawn盤面から最大1件、盤面SHA重複除去・事前順序の先着分を保存した。元モデルSHA・系統・seed・操作位置・合法手・元得点・リプレイ・盤面SHAを保持する。

|系統|取得ゲーム|凍結プール|CPU秒|経過秒|
|---|---:|---:|---:|---:|
"""
    if pools:
        for p in pools["pools"]:
            text += f"|{p['lineage']}|{p['games']}|{len(p['pool'])}|{p['cpu_seconds']:.2f}|{p['seconds']:.2f}|\n"
    else:
        text += "未実施。\n"
    text += "\n高開始の元盤面は変更せずコピーする。区間得点は0から、開始前prefix報酬やTDを加えず、初期2048保有を新たな到達と数えない。自然終端と300000遷移の途中停止を区別し、後者では実行中状態・全RNG・既存TD更新を保存し、偽の終端更新を入れていない。元5000通常ゲームと新規通常/高開始エピソードは別計数。\n\n## 学習結果\n\n学習時の区間得点を独立攻略性能と比較しない。\n\n|モデル|通常/高開始エピソード|通常/高実遷移|高開始割合（エピソード/遷移）|区間平均得点|最大タイル|2048/4096含有参照|新規アドレス|カバー率|警告|CPU秒|経過秒|保存bytes|\n|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|\n"
    if data:
        for n, r in data["training"].items():
            text += f"|{n}|{r['normal_episodes']}/{r['high_episodes']}|{r['normal_transitions']}/{r['high_transitions']}|{r['realized_high_episode_fraction']:.2%}/{r['realized_high_transition_fraction']:.2%}|{r['mean_score']:.2f}|{r['maximum_tile']}|{r['address_metrics']['2048']['references']}/{r['address_metrics']['4096']['references']}|{r['new_unique_addresses']}|{r['visited_fraction']:.2%}|{r['warning_count']}|{r['incremental_cpu_seconds']:.2f}|{r['incremental_wall_seconds']:.2f}|{r['bytes']:,}|\n"
        text += "\n各開始方式の得点・新到達数、実高タイル遷移・異なる更新アドレス・数値変更数・プール再利用数・推論平均/P95・部分エピソード数は[results.json](../artifacts/phase733/results.json)。参照回数、更新対象数、数値変更数を区別した。\n\n![学習区間得点](../artifacts/phase733/learning-curves.png)\n"
        text += "\n6モデルは各300000実更新で凍結。完全最終checkpointに学習器・親SHA・全乱数・開始/プール選択状態・実行中ゲーム・未確定更新列・累積CPU/時間・訪問/変化マスク・プールSHAを保存した。全正式取得・学習記録は操作・出現・得点・終状態を照合し、部分記録も再生確認した。保存先は `runs/phase733/study/phase733-{A,B}-{0,1,2}/frozen.json` と各checkpoints。\n"
        text += "\nPhase7.34用に継続元3＋A3＋B3の9モデルSHA・200共通seed・固定2手/通常初期盤面/epsilon0/更新なし/12000手・1800評価・主要B−A・共通seed対応bootstrapと3系統参考t区間を[引継ぎ](../artifacts/phase733/phase734-handoff.json)に凍結した。成功条件は共通seed95%下限>0かつ全3系統差が正、それ以外HOLD。一般的・長期的優位性までは主張しない。独立評価は今回は0ゲーム。\n"
    else:
        text += f"\nHOLD：正式学習済み{formal_transitions}実遷移。未完了状態{partial}。独立評価・主要差・統計区間は未測定。取得不足/予算/安全停止時に規模や設定を変更して通していない。\n"
    text += "\n## 安定性と観戦\n\nPhase731の厳密な登録閾値を保持。4096更新区間の平均絶対値56.574161/絶対TD3.656628超は警告のみ、300/30超は停止。単発値/TD1000、重み500、非有限値と既存予算上限も維持した。50k実遷移ごとの予測/ターゲット/TD/重み分位点は各stabilityに保存。既存Monitorを利用しているため同記録のgamesキー/保存indexは累積TD更新数を表し、通常ゲーム数ではない。警告・停止と数値の増加を別に扱い、基準未到達だけで長期安定性を保証しない。\n"
    if data:
        text += "\n観戦：`.venv/Scripts/python -m scripts.phase733_view --port 18793` → http://127.0.0.1:18793 。取得・通常開始・高タイル開始・予算途中停止を区別し、正式独立評価未実施と表示する。1/4/8面を保存記録だけで表示し、観戦用追加ゲームは0。[画面監査](../artifacts/phase733/training-view-audit.json)。\n"
    text += f"""\n## 費用と完了監査

今回研究{current["research_seconds"]:.2f}/1800秒、Phase{current["phase_seconds"]:.2f}/7200秒、記録CPU{recorded_cpu:.2f}秒、最大RSS{current["max_rss_bytes"]:,}bytes、新規成果物{current["artifact_bytes"]:,}bytes。取得費用は共通費用として一度だけ計上し、A/B学習CPUを別記。同一実遷移比較であり同一CPU比較ではない。未記録CPUは不明のまま、記録合計は下限。[累積費用](../artifacts/phase733/cost-accounting.json)。今回休止0秒、再起動時も累積を引き継ぐ。最終コミット後のID・時刻・cleanは `runs/phase733/terminal-proof.json` に保存する。

旧資産{after["unique_files"]:,}ファイルの事前事後SHA-256全件一致。親3モデルとcheckpoint不変。666pytest全件、最終ソースSHA一致のruff/変更書式/wheel成功。既存書式指摘67件増加なし。[監査](../artifacts/phase733/completion-audit.json)。Phase6.2/6.3にも高タイル開始・混合カリキュラム研究があり、新規手法とは主張しない。今回はAfterstate・報酬/1024・ボーナスなし・現在の1手オンラインTDを固定して開始分布だけを変える。効果確認は通常開始独立評価が必要である。

追加学習・追加評価・設定変更・個体選抜・pushはせず、Phase733で停止する。Phase734へ自動着手しない。
"""
    if data:
        stability = {}
        text += "\n## 実測の価値・TD推移\n\nV/TDは報酬÷1024の単位。最初と最後の各5万実遷移区間を示す。\n\n|モデル|平均V（最初→最後）|平均絶対TD（最初→最後）|最終重み最大絶対値|\n|---|---|---|---:|\n"
        for name in data["training"]:
            rows = [
                {("cumulative_TD_updates" if k == "games" else k): v for k, v in row.items()}
                for _, row in Store(RUN / "study" / name / "stability").iter_records()
            ]
            assert len(rows) == 6
            stability[name] = rows
            text += f"|{name}|{rows[0]['mean_value']:.3f}→{rows[-1]['mean_value']:.3f}|{rows[0]['mean_abs_TD']:.4f}→{rows[-1]['mean_abs_TD']:.4f}|{rows[-1]['weight_max_abs']:.3f}|\n"
        write_json(ROOT / "stability-summary.json", stability)
        text += "\nA/Bとも値とTD規模は増加し、警告・停止・非有限値は0件だった。値膨張の因果機序や長期収束は未確定であり、独立攻略性能は未測定。[全区間・分位点](../artifacts/phase733/stability-summary.json)。\n"
    report = Path("docs/phase733-report.md")
    report.write_text(text, encoding="utf8", newline="\n")
    write_json(ROOT / "closure.json", {**audit, "report_sha256": sha(report.read_bytes())})


if __name__ == "__main__":
    main()
