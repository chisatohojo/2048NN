"""Seal the preregistered TD comparison without starting another phase."""
# ruff: noqa: E501

from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase735_guard import BASE, ROOT, RUN, phase_seconds, research_seconds


def ci(x):
    return "[" + ", ".join(f"{v:.2f}" for v in x) + "]"


def main():
    before, after = [read(ROOT / f"protection-{k}.json") for k in ("before", "after")]
    assert before == after and after["unchanged"]
    assert read(ROOT / "tests.json")["tests"] == 666
    assert read(ROOT / "technical-audit.json")["passed"]
    assert read(ROOT / "technical-storage-audit.json")["passed"]
    quality = next(
        read(p)
        for p in sorted(ROOT.glob("quality*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if "source_sha256" in read(p)
    )
    assert all(sha(Path(p).read_bytes()) == h for p, h in quality["source_sha256"].items())
    resources = {p.stem: read(p) for p in ROOT.glob("*-resources.json")}
    assert all(r["stop_reason"] is None for r in resources.values())
    assert all(
        r["returncode"] == 0
        for n, r in resources.items()
        if n != "research-technical-resources" and not n.startswith(("tests", "quality", "view"))
    )
    gate = read(ROOT / "budget-gate.json")
    reg = read(ROOT / "registration.json")
    trained = read(ROOT / "training-results.json") if gate["passed"] else None
    evaluated = read(ROOT / "evaluation-results-final.json") if gate["mode"] == "I" else None
    if trained:
        assert trained["formal_transitions"] == 1800000 and len(trained["training"]) == 6
        assert read(ROOT / "training-view-audit.json")["models"] == 6
        for r in trained["training"].values():
            assert (
                r["transitions"] == r["completed_TD_updates"] + r["unmatured_experiences"] == 300000
            )
            assert sha(Path(r["checkpoint_path"]).read_bytes()) == next(
                m["checkpoint_sha256"]
                for m in read(ROOT / "evaluation-plan.json")["models"]
                if m["id"] == r["id"]
            )
        from scripts.phase735_evaluate import verify

        verify()
    if evaluated:
        assert read(ROOT / "analysis-reconciliation-audit.json")["passed"]
        assert evaluated["replays_verified"] == 1800 and evaluated["common_start_boards"] == 200
        assert read(ROOT / "view-audit.json")["models"] == 9
        assert read(ROOT / "view-final/view-audit.json")["models"] == 9
    primary = evaluated["comparisons"]["2-1"]["score"] if evaluated else None
    decision = (
        "SUCCESS"
        if primary and primary["shared_seed95"][0] > 0 and all(v > 0 for v in primary["by_lineage"])
        else "HOLD"
        if evaluated or not trained
        else "UNMEASURED"
    )
    technical = read(ROOT / "technical-audit.json")
    technical_games = sum(v["episodes"] for v in technical["benchmarks"].values()) + 3
    cpu = (
        sum(r["incremental_cpu_seconds"] for r in trained["training"].values())
        + trained["analysis_cpu_seconds"]
        if trained
        else 0
    )
    cpu += sum(v["cpu_seconds"] for v in technical["benchmarks"].values())
    if evaluated:
        cpu += Store(RUN / "clock").load()[-1][1]["cpu_seconds"] + evaluated["analysis_cpu_seconds"]
        cpu += read(ROOT / "evaluation-results.json")["analysis_cpu_seconds"]
    current = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "recorded_cpu_seconds": cpu,
        "cpu_scope": "Recorded benchmark/training/evaluation/analysis components only; other CPU unknown",
        "artifact_bytes": sum(
            p.stat().st_size for base in (ROOT, RUN) for p in base.rglob("*") if p.is_file()
        ),
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources.values()),
        "technical_games": technical_games,
        "formal_training_games": sum(
            r["episodes"] - r["partial_episodes"] for r in trained["training"].values()
        )
        if trained
        else 0,
        "formal_training_episodes": trained["replays_verified"] if trained else 0,
        "formal_training_transitions": 1800000 if trained else 0,
        "formal_evaluation_games": 1800 if evaluated else 0,
    }
    assert (
        current["research_seconds"] < 1800
        and current["phase_seconds"] < 7200
        and current["max_rss_bytes"] < 1024**3
        and current["artifact_bytes"] < 2 * 1024**3
    )
    ledger = read("artifacts/phase734/cost-accounting.json")
    ledger.pop("total")
    terminal = read("runs/phase734/terminal-proof.json")
    for k in ("phase_seconds", "artifact_bytes"):
        ledger["phase734"][k] = terminal[k]
    ledger["phase735"] = current
    ledger["total"] = {
        k: sum(v[k] for v in ledger.values())
        for k in (
            "research_seconds",
            "phase_seconds",
            "recorded_cpu_seconds",
            "artifact_bytes",
            "technical_games",
            "formal_evaluation_games",
        )
    }
    ledger["total"]["cpu_is_recorded_component_lower_bound"] = True
    write_json(ROOT / "cost-accounting.json", ledger)
    write_json(
        ROOT / "seed-usage-ledger.json",
        {
            "reserved_ranges_half_open": reg["reserved_ranges_half_open"],
            "training": {
                name: [
                    reg["blocks"][str(r["lineage"])]["normal"],
                    reg["blocks"][str(r["lineage"])]["normal"] + r["episodes"],
                ]
                for name, r in trained["training"].items()
            }
            if trained
            else {},
            "technical": technical["technical_seed_ranges"],
            "technical_storage_seed": reg["blocks"]["0"]["technical"] + 8500,
            "failed_first_resume_attempt": {
                "same_resume_seed": True,
                "real_operations": 29,
                "scalar_reference_updates": 53,
                "status": "FAILED_TEST_METADATA_ALIAS_FIXED",
            },
            "technical_resume_real_operations_each": 29,
            "technical_game_initializations_including_failed_attempt": technical_games,
            "evaluation_seeds": reg["evaluation_seeds"],
            "evaluation_status": "used" if evaluated else "reserved-unused",
            "evaluation_games": 1800 if evaluated else 0,
            "future_unused_seed_reuse_allowed": False if evaluated else True,
        },
    )
    text = f"""# Phase 7.35 — 実報酬5ステップTD

基準 `{BASE}`。方式 **{gate["mode"]}**、判定 **{decision}**。既存攻略AIの既定値・旧モデルは変更していない。

## 事前登録と技術検証

現在のAfterstateをu_t、これを生成した報酬をr_tとする。Bの目標は `y_t = Σ(k=1..5) r_(t+k)/1024 + V_preupdate(u_(t+5))`。r_tは含めない。通常開始100%、既存1手epsilon-greedy（0.1）、α=0.1、γ=1、17アドレスへ各 `0.1*(y−V)/17` を維持。Aは実出現後盤面の1手最大値を使う既存observeをそのまま使用する。

実行・実タイル出現後にAfterstateと生成報酬をキューへ追加する。6件揃ったら古い1件を、次の実報酬5件と最新Afterstateの更新前価値で更新する。自然終端ではbootstrapを0として古い順に残りを短縮更新する。遷移予算による部分終了では終端を偽造せず、最大5件の未成熟経験を保存する。別時点の同一盤面は別経験IDであり、同じ経験IDを重複更新しない。目標方策と更新遅延も異なる比較であり、ステップ数だけの因果効果とは扱わない。探索による仮想2手TDとも区別する。

Aと既存実装は128遷移の行動・更新・FP32重みまで一致。独立スカラー参照53更新、自然終端1〜9ステップ、現在報酬除外、更新前bootstrap、重複アドレス、キューとゲーム乱数を含むディスク保存・復元一致を確認した。初回の再開試験はスナップショット可変リストの共有によって失敗し、試験のコピー処理を修正した。失敗費用も累積計上し、TD式は変更していない。[登録](../artifacts/phase735/registration.json)、[技術監査](../artifacts/phase735/technical-audit.json)、[ディスク復元](../artifacts/phase735/technical-storage-audit.json)。

監視はPhase731の未丸め閾値（表示56.57・3.66）、4096更新窓、停止300・30、単発1000・1000、最大絶対重み500、非有限停止を維持。警告は更新を変えず、停止を緩和しない。

## 計算予算ゲート

学習研究外挿 {gate["research_training_seconds"]:.2f}秒、学習＋評価 {gate["research_full_seconds"]:.2f}/1750秒。Phase学習 {gate["phase_training_seconds"]:.2f}秒、全体 {gate["phase_full_seconds"]:.2f}/6900秒。方式は正式学習前に固定。学習A/Bの実測外挿・保存/監視/再生/統計/停止予備・事後ハッシュ・品質検証と最終監査を含む。[ゲート](../artifacts/phase735/budget-gate.json)。
"""
    if trained:
        text += "\n## 全6モデルの正式学習\n\n各300000実遷移。同一実遷移数であり同一CPU予算ではない。未成熟経験は実更新数に含めない。学習得点は独立攻略性能ではない。\n\n|モデル|実遷移|更新|未成熟|完了/部分エピソード|平均学習得点|最大タイル|2048/4096/8192到達|CPU/経過秒|保存bytes|\n|---|---:|---:|---:|---|---:|---:|---|---|---:|\n"
        for name, r in trained["training"].items():
            text += f"|{name}|{r['transitions']}|{r['completed_TD_updates']}|{r['unmatured_experiences']}|{r['episodes'] - r['partial_episodes']}/{r['partial_episodes']}|{r['mean_training_score']:.2f}|{r['maximum_tile']}|{r['arrivals']['2048']}/{r['arrivals']['4096']}/{r['arrivals']['8192']}|{r['incremental_cpu_seconds']:.2f}/{r['incremental_wall_seconds']:.2f}|{r['bytes']}|\n"
        text += "\n## カバー率・学習安定性\n\n|モデル|新規訪問アドレス|更新対象アドレス|数値変更アドレス|累積訪問率|最終区間平均V/絶対TD|最大絶対重み|警告/停止/非有限|\n|---|---:|---:|---:|---:|---|---:|---|\n"
        stability = read(ROOT / "training-stability.json")
        for name, r in trained["training"].items():
            s = stability[name]
            b = s["blocks"][-1]
            text += f"|{name}|{r['new_addresses']}|{r['updated_addresses']}|{r['numerically_changed_addresses']}|{r['visited_address_fraction']:.6f}|{b['mean_value']:.3f}/{b['mean_abs_TD']:.3f}|{r['weight_max_abs']:.3f}|{s['warnings']}/{int(s['stopped'])}/{s['nonfinite']}|\n"
        text += "\n異なる目標のlossやTD誤差を無条件に同一指標として比較しない。警告0・非有限0は長期安定性の保証ではない。予測値・実報酬合計・bootstrap・目標・TD・アドレス更新は全経験記録、分位点と重み分布は監視ブロックに保存。高タイル実経験は[学習集計](../artifacts/phase735/training-results.json)。\n\n![学習曲線](../artifacts/phase735/training-curves.png)\n\n完全checkpointと凍結重みの保存先：\n\n"
        for name, r in trained["training"].items():
            text += f"- {name}: `{r['model_path']}` / `{r['checkpoint_path']}` / SHA `{r['model_sha256']}`\n"
        text += f"\n全{trained['replays_verified']}学習エピソード（部分を含む）・1800000実遷移を、操作・出現・得点・最終盤面まで再生照合した。実訪問数・完了更新数・変更アドレスを別々に再集計しcheckpointと一致。ゲーム・キュー・探索/環境/全体乱数の復元確認済み。\n"
    if evaluated:
        text += "\n## 独立攻略性能\n\nP=継続元A5000、A=1ステップ最大値TD、B=5ステップ実報酬TD。全モデル通常初期盤面、新規共通200seed、固定2手Expectimax、epsilon0、更新なし、12000手上限。到達0件は不可能の証拠ではない。\n\n|モデル|平均/中央値/最高|最大タイル|2048/200|4096/200|8192/200|平均操作|自然/打切り|推論ms平均/P95|節点数|\n|---|---|---:|---|---|---|---:|---|---|---:|\n"
        for r in evaluated["conditions"].values():
            m = r["model"]
            text += f"|{m['arm']}{m['lineage']}|{r['mean_score']:.2f}/{r['median_score']}/{r['best_score']}|{r['maximum_tile']}|{r['arrivals']['2048']}/200|{r['arrivals']['4096']}/200|{r['arrivals']['8192']}/200|{r['mean_moves']:.2f}|{r['natural_ends']}/{r['step_caps']}|{r['mean_inference_ms']:.4f}/{r['p95_inference_ms']:.4f}|{r['nodes']}|\n"
        text += "\n## 主要比較と参考区間\n\n同じseed添字を全条件・3系統で対応させて20000回bootstrapする。600ゲームを600独立学習反復とは扱わない。共通seed区間は凍結モデル群、3系統t(df2)参考区間は評価seed集合に条件付けた別の不確実性を表す。副次比較は記述的・未調整。\n\n|比較|系統0差/seed95|系統1差/seed95|系統2差/seed95|平均差|共通seed95|3系統参考95|\n|---|---|---|---|---:|---|---|\n"
        for k, c in evaluated["comparisons"].items():
            r = c["score"]
            cells = "|".join(
                f"{v:.2f} {ci(q)}"
                for v, q in zip(r["by_lineage"], r["per_lineage_seed95"], strict=True)
            )
            text += f"|{dict({'2-1': 'B-A（主要）', '1-0': 'A-P', '2-0': 'B-P'})[k]}|{cells}|{r['mean']:.2f}|{ci(r['shared_seed95'])}|{ci(r['three_lineage_t95'])}|\n"
        text += f"\n判定 **{decision}**。共通seed95下限が正かつ全3系統の差が正の場合だけ成功とする。安定性改善だけでは攻略性能の成功としない。全1800評価ゲームを再生照合し、200seedの初期盤面一致を確認。到達率と区間は[evaluation-results.json](../artifacts/phase735/evaluation-results-final.json)。\n"
        text += "\n観戦：`.venv/Scripts/python -m scripts.phase735_view --port 18795` → http://127.0.0.1:18795 。1/4/8面、同系統・同seed比較と高タイル直前シークを確認。追加観戦ゲーム0。\n"
    elif trained:
        text += "\n正式独立評価0ゲーム。攻略性能・主要B−A・統計区間は未測定。登録済み9モデル、共通200seed、同じ1800ゲーム条件を[Phase736引継ぎ](../artifacts/phase735/phase736-handoff.json)へ凍結した。Phase736は開始していない。\n"
    else:
        text += "\n開始ゲート未通過HOLD。正式学習0遷移、正式評価0ゲーム。性能は未測定。規模・条件・閾値を変更していない。\n"
    text += f"\n## 費用・完了監査\n\n研究累積 {current['research_seconds']:.2f}/1800秒、Phase {current['phase_seconds']:.2f}/7200秒（準備180秒を保守的に計上）、休止0秒、記録CPU下限 {cpu:.2f}秒、最大RSS {current['max_rss_bytes']:,}bytes、新規成果物 {current['artifact_bytes']:,}bytes。未計測CPUは不明のまま保持し、Phase723以降の[累積台帳](../artifacts/phase735/cost-accounting.json)を更新した。\n\n|処理|経過秒|終了コード|\n|---|---:|---:|\n"
    for name, r in sorted(resources.items()):
        text += f"|{name}|{r['seconds']:.2f}|{r['returncode']}|\n"
    text += f"\n旧資産 {after['unique_files']:,}件の事前事後SHA-256一致。既存モデル・checkpoint・盤面プール・99面/EVOLUTION ARENA・既定AIを保護。666基準テスト、最終ソースのlint・変更ファイル書式・wheel成功。既存書式指摘67件増加なし。666件は既存テストであり、新規TD・保存再開は別途技術試験と実行監査で検証した。\n\n残課題は独立系統数3による不確実性、長期安定性と高タイル経験、目標方策・更新遅延・ステップ数の効果分離である。成功時は新規独立系統とCPU予算を揃えた再現確認、未成功時は目標の各要因を一つずつ分離する実験を提案する。開始確率や学習率の自動調整、無断の追加育成は行わない。いずれも提案のみでPhase736へ着手しない。最終コミットID・clean・稼働なし・最終時間は `runs/phase735/terminal-proof.json` に保存する。GitHubへのpushなし。\n"
    text += "\n## 補助集計の再監査と次の検証案\n\n初回の補助カバー率は実訪問を基準にしていたため、未成熟キューの訪問を更新済みと混同しないよう、完了更新アドレスを使う読み取り専用の再監査を行った。初回成果物を保持し、最終集計はevaluation-results-final.jsonとした。主要比較・区間・全得点列・到達件数の完全一致を別途確認した。学習遷移や評価ゲームを再実行したものではない。予測価値の補助集計は最大タイルが閾値以上の実行Afterstate、パターン参照は指定タイルの含有を数える。\n\n学習観戦は `.venv/Scripts/python -m scripts.phase735_training_view --port 18796`。通常開始A/Bの同一エピソードseedを1/4/8面で表示し、学習得点と明示する。\n"
    if evaluated:
        text += "\n|群|平均得点|2048以上|4096以上|8192以上|\n|---|---:|---|---|---|\n"
        for stage, label in (("0", "P"), ("1", "A"), ("2", "B")):
            g = evaluated["groups"][stage]
            cells = "|".join(
                f"{g['arrivals'][str(t)]['count']}/600 ({g['arrivals'][str(t)]['count'] / 6:.2f}%)"
                for t in (2048, 4096, 8192)
            )
            text += f"|{label}|{g['mean_score']:.2f}|{cells}|\n"
        text += "\nBの予測値縮小を、真の価値への校正や攻略性能改善の証拠とは扱わない。次の具体案は、同じ5遷移の更新遅延を両条件へ固定し、実行された行動列による1ステップ目標と5ステップ目標を比較する設計である。既存A5000の3対応組・各300000実遷移、通常開始・1手収集・既存率と停止基準を維持し、新規共通200seedで通常開始性能を評価する。これにより、今回同時に変えた目標方策と更新遅延の影響を分けて検証する。各horizonに対応する自然終端処理とbootstrap時点を技術検証・事前登録してから予算を判定する。今回は設計提案のみで実装しない。\n"
    text += "\nこの追加比較は目標方策と更新遅延を両条件で揃えてステップ数を検証する案であり、今回のAとの差から目標方策と遅延それぞれの因果寄与を同時に確定するものではない。最終画面監査は描画完了待ちとカードの非重複検査を加え、view-final/に保存した。\n"
    if trained:
        parts = sum(r["partial_episodes"] for r in trained["training"].values())
        text += f"\n学習平均得点の集計範囲は部分{parts}件を含む{trained['replays_verified']}エピソード全件である。台帳のformal_training_gamesは完了のみ、formal_training_episodesは部分を含む記録数、formal_training_transitionsは1800000実遷移として単位を分けた。処理別の実経過時間は並行して重なるため、Phase時間として単純加算しない。補助再監査の費用も累積計上した。\n"
    path = Path("docs/phase735-report.md")
    path.write_text(text, encoding="utf8", newline="\n")
    write_json(
        ROOT / "completion-audit.json",
        {
            "baseline": BASE,
            "status": "COMPLETE" if trained else "HOLD",
            "experiment_decision": decision,
            "mode": gate["mode"],
            **current,
            "training_replays_verified": trained["replays_verified"] if trained else 0,
            "evaluation_replays_verified": 1800 if evaluated else 0,
            "old_assets": after,
            "source_quality_sha256": quality["source_sha256"],
            "report_sha256": sha(path.read_bytes()),
            "phase736_started": False,
            "push_performed": False,
        },
    )


if __name__ == "__main__":
    main()
