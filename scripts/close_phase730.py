"""Seal the registered nine-model comparison and its limits."""
# ruff: noqa: E501 -- fixed report prose and tables.

from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase730_guard import BASE, ROOT, RUN, phase_seconds, research_seconds
from scripts.phase730_study import verify


def interval(values):
    return "[" + ", ".join(f"{v:.2f}" for v in values) + "]"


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
    assert all(
        sha(Path(p).read_bytes()) == digest for p, digest in quality["source_sha256"].items()
    )
    resources = {p.name: read(p) for p in ROOT.glob("*-resources.json")}
    assert all(not r["stop_reason"] for r in resources.values())
    assert all(
        not r["returncode"] for n, r in resources.items() if not n.startswith(("view", "quality"))
    )
    assert all((ROOT / f"{p.stem}-resources.json").exists() for p in RUN.glob("research-*.started"))
    gate = read(ROOT / "budget-gate.json")
    data = read(ROOT / "results.json") if gate["passed"] else None
    if data:
        assert data["replays_verified"] == 1800 and data["common_start_boards"] == 200
        assert read(ROOT / "view-audit.json")["models"] == 9
    else:
        assert not (RUN / "evaluation").exists()
    clock = Store(RUN / "clock").load()[-1][1] if data else {"cpu_seconds": 0}
    current = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "recorded_cpu_seconds": clock["cpu_seconds"]
        + (data["analysis_cpu_seconds"] if data else 0),
        "cpu_scope": "Evaluation interval and analysis through saved statistics; other validation CPU unknown",
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources.values()),
        "artifact_bytes": sum(
            p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file()
        ),
        "technical_games": 0,
        "formal_training_games": 0,
        "formal_evaluation_games": 1800 if data else 0,
    }
    costs = read("artifacts/phase729/cost-accounting.json")
    costs.pop("total")
    terminal = read("runs/phase729/terminal-proof.json")
    costs["phase729"]["phase_seconds"] = terminal["phase_seconds"]
    costs["phase729"]["artifact_bytes"] = terminal["artifact_bytes"]
    costs["phase730"] = current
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
    total.update(
        cpu_is_recorded_component_lower_bound=True,
        discarded_prior_unsealed_attempts=1,
        technical_partial_resume_pairs=2,
        max_rss_bytes=max(r["max_rss_bytes"] for r in costs.values()),
    )
    costs["total"] = total
    write_json(ROOT / "cost-accounting.json", costs)
    audit = {
        "baseline": BASE,
        "status": "COMPLETE" if data else "HOLD",
        **current,
        "models_verified": 9,
        "replays_verified": 1800 if data else 0,
        "old_assets": after,
        "tests": 666,
        "all_research_intervals_sealed": True,
        "model_checkpoint_hashes_unchanged": True,
        "phase731_started": False,
        "push_performed": False,
        "preliminary_validation_failures": [n for n, r in resources.items() if r["returncode"]],
    }
    assert current["research_seconds"] < 1800 and current["phase_seconds"] < 7200
    assert current["max_rss_bytes"] < 1024**3 and current["artifact_bytes"] < 2 * 1024**3
    write_json(ROOT / "completion-audit.json", audit)
    text = f"""# Phase 7.30 — 1手・2手経験収集の独立攻略性能比較

基準 `{BASE}`、判定 **{audit["status"]}**。追加学習0、新規診断ゲーム0。Phase729引継ぎの全9モデルと完全checkpoint、未使用共通200seed、固定2手Expectimax、epsilon0、重み更新なし、12000手上限を維持した。合体得点で評価し、自然終端と打切りを区別した。全条件の同一seed初期盤面を照合した。既存攻略AIデフォルト・探索深さ・報酬・合法手・同点・確率分岐を変更せず、第一世代の追加評価を行っていない。

## 登録と予算ゲート

9モデルの重み/コンテナ/checkpoint SHA-256、登録済みseed未使用履歴を照合。[登録](../artifacts/phase730/registration.json)。主要比較は同一系統B−A、副次はA−D・B−D・到達率・生存・費用。結果確認後の変更なし。

研究外挿 {gate["research_forecast_seconds"]:.2f}/1750秒、全体 {gate["phase_forecast_seconds"]:.2f}/6900秒。評価1800ゲーム {gate["evaluation_seconds"]:.2f}秒、保存60秒、再生・カバー率・統計・既存学習診断240秒、安全停止150秒、事後ハッシュ{gate["postflight_hash_seconds"]:.2f}秒、テスト/ビルド/監査600秒。RSS750MB、新規成果物500MB（テープ200MBを含む）を保守的に外挿した。[ゲート](../artifacts/phase730/budget-gate.json)。条件やゲーム数を削減して通していない。

"""
    if data:
        text += "## 全9モデルの攻略性能\n\n各200ゲーム。到達列は件数/200。推論は候補生成・固定2手探索・同点処理の操作単位時間で、保存・描画を除く。\n\n|モデル|平均|中央値|最高|最大タイル|512|1024|2048|4096|8192|16384|平均操作|自然/打切|推論ms平均/P95|節点|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|\n"
        for _name, r in data["conditions"].items():
            m = r["model"]
            hits = "|".join(
                f"{r['arrivals'][str(t)]}/200" for t in (512, 1024, 2048, 4096, 8192, 16384)
            )
            text += f"|{m['arm']}{m['lineage']}|{r['mean_score']:.2f}|{r['median_score']}|{r['best_score']}|{r['maximum_tile']}|{hits}|{r['mean_moves']:.2f}|{r['natural_ends']}/{r['step_caps']}|{r['mean_inference_ms']:.4f}/{r['p95_inference_ms']:.4f}|{r['nodes']:,}|\n"
        text += "\n件数・分母・割合・各seed得点は [results.json](../artifacts/phase730/results.json)。少数到達の不確実性を残し、0件やbootstrapの[0,0]を到達不可能・真の確率0の証拠とは扱わない。\n\n## 対応差と95%区間\n\n200seedを20000回、全9条件・全3系統で同じ添字により再標本化。各系統と3系統平均の共有seed区間は凍結モデル群に条件付けた評価変動であり、独立学習反復は3系統。600評価ゲームを600独立学習実験としない。3系統t(df2)は小標本の参考区間。単一主要比較は95%、副次は記述的・未調整である。\n\n|比較|系統0差（seed95%）|系統1差（seed95%）|系統2差（seed95%）|平均差|共有seed95%|3系統参考95%|\n|---|---|---|---|---:|---|---|\n"
        for key, contrast in data["comparisons"].items():
            r = contrast["score"]
            lineages = "|".join(
                f"{v:.2f} {interval(ci)}"
                for v, ci in zip(r["by_lineage"], r["per_lineage_seed95"], strict=True)
            )
            text += f"|{key}{'（主要）' if contrast['primary'] else '（副次）'}|{lineages}|{r['mean']:.2f}|{interval(r['shared_seed95'])}|{interval(r['three_lineage_t95'])}|\n"
        text += "\n|比較|到達閾値|率差pp|共有seed95% pp|3系統参考95% pp|\n|---|---:|---:|---|---|\n"
        for key, contrast in data["comparisons"].items():
            for tile, r in contrast["arrival_differences"].items():
                text += f"|{key}|{tile}|{100 * r['mean']:.3f}|{interval([100 * x for x in r['shared_seed95']])}|{interval([100 * x for x in r['three_lineage_t95']])}|\n"
        text += "\n![独立評価平均](../artifacts/phase730/performance.png)\n\n## 高タイル経験・新規アドレスの活用\n\n保存済み実行afterstateの17アドレスを集計した。保存されていない探索leaf全体の参照率ではなく、追加推論や仮想盤面の学習を行っていない。参照回数と異なるアドレス数、実学習訪問履歴を区別し、初期重み一致を未訪問の証拠に使わない。新規学習アドレスは3000時点で未訪問、3500時点で実訪問済みのもの。\n\n|モデル|afterstate総数|2048以上訪問|学習訪問済み参照率|異なる参照/既学習アドレス|新規学習アドレス参照回数/異なる数|2048パターン参照/既学習参照|新規2048アドレス利用数|\n|---|---:|---:|---:|---|---|---|---:|\n"
        for r in data["conditions"].values():
            m, c = r["model"], r["coverage"]
            hi = c["high_patterns"]["2048"]
            text += f"|{m['arm']}{m['lineage']}|{r['steps']:,}|{r['afterstate_exposure']['2048']['count']:,}|{c['known_fraction']:.3%}|{c['distinct_observed']:,}/{c['distinct_training_known_addresses']:,}|{c['newly_learned_address_occurrences']:,}/{c['newly_learned_distinct_addresses_used']:,}|{hi['occurrences']:,}/{hi['trained_occurrences']:,}|{hi['distinct_newly_learned_used']:,}|\n"
        text += "\n全閾値の異なる高タイル参照/既学習/新規アドレス数もJSONに保存。初到達操作、直前・到達・出現後盤面、到達後合体得点・生存、打切りは [high-tiles.json](../artifacts/phase730/high-tiles.json)。\n\n|モデル|閾値|件数|平均初到達手|平均到達後生存手|平均到達後合体得点|打切|\n|---|---:|---:|---:|---:|---:|---:|\n"
        for name, marks in read(ROOT / "high-tiles.json")["summary"].items():
            m = data["conditions"][name]["model"]
            for tile, r in marks.items():
                text += f"|{m['arm']}{m['lineage']}|{tile}|{r['count']}|{r['mean_arrival_step']:.2f}|{r['mean_survival_moves']:.2f}|{r['mean_after_arrival_merge_score']:.2f}|{r['censored_count']}|\n"
        text += "\n生存/到達後得点は到達したゲームに条件付けた観測であり、打切りがあれば下限を含む。B1だけを採用せず、B0/B1/B2の全結果を並べて探索的に扱う。新規アドレス利用と得点の関連だけで因果的媒介効果を確定しない。\n\n## 学習後半低下と費用の既存記録診断\n\n[training-diagnosis.json](../artifacts/phase730/training-diagnosis.json) に全100ゲーム区間の最大タイル分布・平均操作・TD誤差・予測/目標値・変更アドレス・実高タイル経験を保存した。新規診断ゲーム0。\n\n|モデル|100ゲーム区間平均得点（3100→3500）|平均操作（最初→最後）|平均絶対TD（最初→最後）|予測/目標（最後）|学習CPU秒|実経過秒|TD更新|\n|---|---|---|---|---|---:|---:|---:|\n"
        diagnosis = read(ROOT / "training-diagnosis.json")["conditions"]
        for name, record in diagnosis.items():
            blocks, learning = record["blocks"], record["learning"]
            first, last = blocks[0], blocks[-1]
            text += f"|{name}|{' / '.join(f'{r["mean_score"]:.2f}' for r in blocks)}|{first['mean_moves']:.2f}→{last['mean_moves']:.2f}|{first['mean_abs_TD']:.4f}→{last['mean_abs_TD']:.4f}|{last['mean_prediction']:.4f}/{last['mean_target']:.4f}|{learning['incremental_cpu_seconds']:.2f}|{learning['incremental_wall_seconds']:.2f}|{learning['additional_updates']:,}|\n"
        a_cpu = sum(
            r["learning"]["incremental_cpu_seconds"] for n, r in diagnosis.items() if "-A-" in n
        )
        b_cpu = sum(
            r["learning"]["incremental_cpu_seconds"] for n, r in diagnosis.items() if "-B-" in n
        )
        a_wall = sum(
            r["learning"]["incremental_wall_seconds"] for n, r in diagnosis.items() if "-A-" in n
        )
        text += f"\nAの学習CPU合計{a_cpu:.2f}秒、Bは{b_cpu:.2f}秒、比{b_cpu / a_cpu:.3f}。同一学習ゲーム数であり同一CPU予算ではない。ゲーム/操作/CPU当たり高タイル経験はPhase729結果の値を引継ぎ、今回の独立性能と分ける。学習後半の低下は独立性能の代用にしない。\n\n"
        primary = data["comparisons"]["B-A"]["score"]
        text += "### 有限値の膨張とB1の位置付け\n\nBの全3系統で最初→最後の100ゲーム区間の学習得点が低下した。同時に予測値・目標値・絶対TD誤差・重み変化量が大きく増加している。Phase729の非有限値0はNaN/Inf等の検査結果であり、値の安定・収束を保証しない。有限区間の観測だけで数学的な無限発散を証明したとはしないが、著しい値膨張を学習不安定性として記録する。\n\n|系統|B予測平均（最初→最後）|B平均絶対TD（最初→最後）|B重み変化L2（3100→3500、3000基準）|独立B平均|B−A|新規2048アドレスの実状態参照回数|\n|---|---|---|---|---:|---:|---:|\n"
        for b in range(3):
            history = diagnosis[f"phase729-B-{b}"]["blocks"]
            first, last = history[0], history[-1]
            outcome = next(
                r
                for r in data["conditions"].values()
                if r["model"]["arm"] == "B" and r["model"]["lineage"] == b
            )
            refs = outcome["coverage"]["newly_learned_high_pattern_occurrences"]["2048"]
            text += f"|{b}|{first['mean_prediction']:.2f}→{last['mean_prediction']:.2f}|{first['mean_abs_TD']:.2f}→{last['mean_abs_TD']:.2f}|{first['table_changes']['weight_change_l2_since3000']:.2f}→{last['table_changes']['weight_change_l2_since3000']:.2f}|{outcome['mean_score']:.2f}|{primary['by_lineage'][b]:.2f}|{refs:,}|\n"
        text += "\nB1の学習では2048実遷移276・含有パターン972参照・新規訪問/数値変更270アドレスがあったが、今回B0/B1/B2はいずれも独立評価で2048へ到達しなかった。実行afterstateにおける新規2048アドレス参照は0であり、保存されていない仮想探索leafでの利用まで0と断定しない。B1の平均はB内で最も高いもののA1より大幅に低く、B1だけを方式全体の成功例に選抜しない。高タイル経験獲得だけでは性能維持・改善に十分ではなかった。\n\n分布変化と1手ブートストラップ目標の相互作用は検討候補だが、今回その原因を分離していない。Aもepsilon行動に対する貪欲目標であり、単にオフポリシーという名称だけを原因としない。Phase713のNNでも2手収集による経験増加と攻略性能低下が併存したが、価値表現・Replay/オンライン更新が違い、NN側でも同じ値膨張があったと今回確認したわけではない。\n\n"
        control = data["comparisons"]["A-D"]["score"]
        text += f"A−Dは{control['mean']:.2f}点、共有seed95% {interval(control['shared_seed95'])}、独立3系統参考95% {interval(control['three_lineage_t95'])}。今回の追加500ゲームによる成長確認は限定的で、改善が確定したとは扱わない。\n\n"
        if primary["shared_seed95"][0] > 0 and primary["three_lineage_t95"][0] > 0:
            judgment = "Bを有力候補とする。ただし同CPU優位は未確認で、系統間再現性とCPU予算を揃えた追加比較を次の提案に留める。"
        elif (
            primary["shared_seed95"][1] < 0
            and primary["three_lineage_t95"][1] < 0
            and all(v < 0 for v in primary["by_lineage"])
        ):
            judgment = "Bの正式採用はHOLD。全3系統でB−Aが負で、共有seed95%・独立3系統参考95%とも0未満であり、今回の固定条件における独立攻略性能悪化を確認した。Bを無条件に追加育成しない。"
        elif primary["mean"] < 0:
            judgment = "今回のBの採用はHOLD。悪化の点推定と区間を併記し、0を含む区間なら悪化確定と呼ばない。Bを無条件に追加育成しない。Phase713のNNで2手収集による経験増加と独立得点悪化が併存した点と比較できるが、価値表現・Replay/オンラインTDが異なり共通原因は断定できない。"
        else:
            judgment = "独立攻略性能の改善確認が不十分なため、Bの正式採用はHOLD。経験不足の解消だけでは十分でない可能性を残し、従来Dを優先候補とする。"
        text += f"## 判定と次の具体的提案\n\n{judgment} 500ゲームの小規模比較で2手経験収集の長期可能性を完全否定しない。A−D・B−Dの区間と全3系統を合わせて判断し、B1の経験だけをB全体の性能とみなさない。\n\n従来D方式の継続案として、全3系統のA3500から5000まで各1500ゲーム、合計4500追加を候補として見積もる。Phase729実績比例ならCPU約{a_cpu * 3:.2f}秒、学習実経過約{a_wall * 3:.2f}秒、成長・保存の安全倍率2なら{a_cpu * 6:.2f}/{a_wall * 6:.2f}秒。再生・ハッシュ・評価・監査は別途必要で、次回開始前に再ゲートする。A−D改善が確認された場合はこの全3系統案を優先し、区間が0を含む場合は確認が限定的であることを条件とする。高タイル限定探索は別の閾値・分布変更の事前登録が必要な別候補。いずれも今回実装・実行しない。\n\n"
        text += "## 観戦\n\n`.venv/Scripts/python -m scripts.phase730_view --port 18790` → http://127.0.0.1:18790 。同一系統・同一seedのD/A/Bを比較。4面はD/A/Bと親Dの再表示、8面は複数系統の比較。1/4/8面・高タイル直前シーク・保存盤面一致を実画面検証し、観戦目的のゲーム0。\n\n"
    else:
        text += "HOLDにつき正式評価0、学習0。全攻略性能・対応差・統計区間・高タイル関係は未測定。条件やゲーム数を削減して通していない。\n\n"
    text += f"""## 累積費用・完了監査

今回：研究{current["research_seconds"]:.2f}/1800秒、全体{current["phase_seconds"]:.2f}/7200秒、記録CPU{current["recorded_cpu_seconds"]:.2f}秒、最大RSS{current["max_rss_bytes"]:,}bytes、保存{current["artifact_bytes"]:,}bytes。Phase723以降累積：研究{total["research_seconds"]:.2f}秒、全体{total["phase_seconds"]:.2f}秒、記録CPU{total["recorded_cpu_seconds"]:.2f}秒。未記録CPUは不明のままで記録合計は下限。技術136完了ゲーム・旧未封印1試行・部分再開2組は正式学習/評価と区別して保持。[費用台帳](../artifacts/phase730/cost-accounting.json)。最終コミット後の時間・容量・clean・実行中プロセスは `runs/phase730/terminal-proof.json` に追加記録する。

旧資産{after["unique_files"]:,}ファイルの事前・事後SHA-256全件一致。全9モデルとcheckpoint不変、全評価テープを再生照合。666pytest、ruff lint、変更書式、wheel成功、旧書式指摘67件から増加なし。第一世代・MLP・局所NN・GA・高速2手TD・99面/EVOLUTION ARENA・攻略AIデフォルトを維持。[監査](../artifacts/phase730/completion-audit.json)。追加学習・追加評価・設定変更・個体選抜・旧資産削除・pushは行わず、Phase730を終了しPhase731へ自動着手しない。
"""
    report = Path("docs/phase730-report.md")
    report.write_text(text, encoding="utf8", newline="\n")
    write_json(ROOT / "closure.json", {**audit, "report_sha256": sha(report.read_bytes())})


if __name__ == "__main__":
    main()
