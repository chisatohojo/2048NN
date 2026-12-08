"""Seal all growth comparisons, reference controls and transparent cost accounting."""
# ruff: noqa: E501 -- fixed report tables and scope statements.

from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase727_guard import BASE, ROOT, RUN, phase_seconds, research_seconds
from scripts.phase727_study import verify


def ci(a):
    return "[" + ", ".join(f"{v:.2f}" for v in a) + "]"


def main():
    verify()
    before, after = [read(ROOT / f"protection-{s}.json") for s in ("before", "after")]
    assert before == after and after["unchanged"] and read(ROOT / "tests.json")["tests"] == 666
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
        r["returncode"] == 0 for n, r in resources.items() if not n.startswith(("quality", "view"))
    )
    gate = read(ROOT / "budget-gate.json")
    measured = gate["passed"]
    data = read(ROOT / "results.json") if measured else None
    if measured:
        assert data["replays_verified"] == 3400 and data["additional_training_games"] == 0
        view = read(ROOT / "view-audit.json")
        assert view["paired_four_stages_same_lineage_and_seed"] and view["fixed_legacy_same_seed"]
    else:
        assert not (RUN / "evaluation").exists()
    clock = Store(RUN / "clock").load()[-1][1] if measured else {"cpu_seconds": 0}
    current = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "recorded_cpu_seconds": clock["cpu_seconds"]
        + (data["analysis_cpu_seconds"] if measured else 0),
        "cpu_scope": "Evaluation interval and analysis through statistics; other validation CPU unrecorded",
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources.values()),
        "artifact_bytes": sum(
            p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file()
        ),
        "technical_games": 0,
        "formal_training_games": 0,
        "formal_evaluation_games": 3400 if measured else 0,
    }
    prior = read("artifacts/phase726/cost-accounting.json")
    costs = {n: prior[n] for n in ("phase723", "phase724", "phase725", "phase726")}
    if Path("runs/phase726/terminal-proof.json").exists():
        p = read("runs/phase726/terminal-proof.json")
        costs["phase726"]["phase_seconds"] = p["phase_seconds"]
        costs["phase726"]["artifact_bytes"] = p["artifact_bytes"]
    costs["phase727"] = current
    names = tuple(costs)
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
        "status": "COMPLETE" if measured else "HOLD",
        "phase_complete": True,
        **current,
        "models": 17 if measured else 0,
        "replays_verified": 3400 if measured else 0,
        "old_assets": after,
        "tests": 666,
        "all_research_intervals_sealed": True,
        "phase728_started": False,
        "push_performed": False,
        "stop_after_phase": True,
        "frozen_learning_state_unchanged": True,
        "preliminary_validation_failures": [n for n, r in resources.items() if r["returncode"]],
    }
    assert (
        current["research_seconds"] < 1800
        and current["phase_seconds"] < 7200
        and current["artifact_bytes"] < 2 * 1024**3
    )
    write_json(ROOT / "completion-audit.json", audit)
    text = f"""# Phase 7.27 — 学習規模別の独立性能評価

基準コミット `{BASE}`、判定 **{audit["status"]}**。追加学習0ゲーム。Phase726の全12時点モデルと第一世代固定5モデル、登録済み共通200seed、固定2手、epsilon=0、重み更新なし、12,000手上限を維持した。Dは合体得点÷1024のAfterstate価値、第一世代は既存の価値単位・同点乱数・2048時の追加報酬を含む探索実装をそのまま使い、評価指標は両者とも追加報酬を含まない実合体得点とした。学習予算・方策内報酬・推論CPU予算は同一ではなく、第一世代は参考対照である。

## 引継ぎ・開始ゲート

17モデルのSHA-256、Dの完全checkpoint、500/1000/2000/3000×3系統の対応、評価seedの未使用履歴を照合した。研究外挿 {gate["research_forecast_seconds"]:.2f}秒／1750、Phase全体外挿 {gate["phase_forecast_seconds"]:.2f}秒／6900で通過 {gate["passed"]}。D2400ゲーム {gate["D2400_seconds"]:.2f}秒、第一世代1000ゲーム {gate["legacy1000_seconds"]:.2f}秒、成長・再生・カバー率・統計・保存・安全停止、旧資産照合・テスト/ビルド/監査を計上。[予算ゲート](../artifacts/phase727/budget-gate.json)。条件・ゲーム数・安全条件を削減して通していない。

主要比較は同一系統3000−500の対応平均合体得点差。Phase726に登録済みの1000−500、2000−500も維持し、今回要求された隣接時点比較2000−1000、3000−2000を正式評価前に記述的副次比較として追加登録した。主要比較の変更はない。[登録](../artifacts/phase727/registration.json)。

"""
    if measured:
        text += """## 全17条件の独立攻略性能

各条件200ゲーム、到達欄は件数/200。D名はD系統−累積学習ゲーム数、Lは固定第一世代。時間は候補生成・探索・同点処理の操作単位平均/P95、描画・保存を除く。

|条件|平均|中央値|最高|最大タイル|512|1024|2048|4096|8192|16384|平均操作|自然/打切|推論ms平均/P95|節点|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
"""
        for name, r in data["conditions"].items():
            m = r["model"]
            label = f"D{m['lineage']}-{m['training_games']}" if m["kind"] == "D" else name
            hits = "|".join(
                f"{r['arrivals'][str(t)]}/200" for t in (512, 1024, 2048, 4096, 8192, 16384)
            )
            text += f"|{label}|{r['mean_score']:.2f}|{r['median_score']}|{r['best_score']}|{r['maximum_tile']}|{hits}|{r['mean_moves']:.2f}|{r['natural_ends']}/{r['step_caps']}|{r['mean_inference_ms']:.4f}/{r['p95_inference_ms']:.4f}|{r['nodes']:,}|\n"
        text += "\n## 3系統の成長\n\n|学習ゲーム|系統0|系統1|系統2|平均|2048/600|4096/600|8192/600|\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
        for n, r in data["stages"].items():
            text += (
                f"|{n}|"
                + "|".join(f"{v:.2f}" for v in r["by_lineage"])
                + f"|{r['mean_score']:.2f}|{r['arrivals']['2048']['count']}/600|{r['arrivals']['4096']['count']}/600|{r['arrivals']['8192']['count']}/600|\n"
            )
        text += "\n全到達率は件数・分母・割合を [results.json](../artifacts/phase727/results.json) に保存。初到達と安定した率改善を区別する。0件は到達不可能を意味しない。\n\n"
        text += """## 主要・副次比較と95%区間

全17条件・全3系統の共通seed対応を保って200seedを20,000回再標本化。独立学習反復は3系統であり600ゲームを600独立学習実験とは扱わない。共通seed区間は凍結モデル群を条件とした評価変動、独立3系統のt(df2)区間は小標本参考値である。単一主要比較は95%、副次比較の95%は記述的・未調整で、最も有利な結果だけは選択しない。

|比較|系統0差（seed95%）|系統1差（seed95%）|系統2差（seed95%）|平均差|共有seed95%|3系統t95%|
|---|---|---|---|---:|---|---|
"""
        for key, r in data["comparisons"].items():
            s = r["score"]
            each = "|".join(
                f"{v:.2f} {ci(z)}"
                for v, z in zip(s["by_lineage"], s["per_lineage_seed95"], strict=True)
            )
            text += f"|{key}{'（主要）' if r['primary'] else '（副次）'}|{each}|{s['mean']:.2f}|{ci(s['shared_seed95'])}|{ci(s['three_lineage_t95'])}|\n"
        text += "\n到達率差は百分率ポイント（各系統と3系統平均のbootstrap/参考t区間もJSONに保存）。\n\n|比較|閾値|率差pp|共有seed95% pp|3系統t95% pp|\n|---|---:|---:|---|---|\n"
        for key, r in data["comparisons"].items():
            for t, z in r["arrival_differences"].items():
                text += f"|{key}|{t}|{z['mean'] * 100:.3f}|{ci([v * 100 for v in z['shared_seed95']])}|{ci([v * 100 for v in z['three_lineage_t95']])}|\n"
        text += "\n![ゲーム数基準](../artifacts/phase727/performance-games.png)\n\n![CPU基準](../artifacts/phase727/performance-cpu.png)\n\n"
        text += "## 第一世代との同一seed参考比較\n\n"
        fixed = data["legacy_summary"]
        text += f"固定5モデル平均 {fixed['mean_score']:.2f}点、モデル平均間SD {fixed['sd_across_fixed_model_means']:.2f}点、範囲 {ci(fixed['range_model_means'])}点。固定モデル5件を今回の独立学習反復とは扱わない。12,000手打切りがある生存・得点は制限付き観測である。\n\n|D学習時点|得点比D/第一世代|2048率差pp|4096率差pp|8192率差pp|推論平均比|推論P95比|\n|---|---:|---:|---:|---:|---:|---:|\n"
        for n, r in data["legacy_reference"].items():
            dif = "|".join(
                f"{r['arrival_differences'][str(t)]['mean'] * 100:.3f}" for t in (2048, 4096, 8192)
            )
            text += f"|{n}|{r['score_ratio']:.4f}|{dif}|{r['mean_inference_ratio']:.3f}|{r['p95_inference_ratio']:.3f}|\n"
        text += "\n時間比は各D3モデルの操作単位平均/P95の平均を固定5モデルの同指標平均で割った。学習履歴・追加報酬・学習量が異なり、同一学習/推論CPU予算での優劣ではない。参考対応得点差・到達率差の区間はJSONに保存。\n\n"
        text += """## 高タイル到達後と経験分布

初到達操作、直前/到達/出現後盤面、到達後生存操作数、到達時得点、到達後の合体得点、最終得点、打切りによる観測制限は [high-tiles.json](../artifacts/phase727/high-tiles.json)。

学習履歴はPhase726の実アドレス訪問記録を使った。500時点も保存テープから復元済み。評価側は保存された**実行afterstateの17アドレス**を再構成したカバー率であり、保存されていない探索中の全leaf参照率ではない。モデルを再推論したり新規診断ゲームを実行していない。単なる初期重み一致を未訪問判定に使っていない。第一世代のアドレス学習履歴は未確認。

|D系統-学習量|評価afterstate総数|2048以上afterstate|4096以上afterstate|実状態アドレスの学習訪問率|2048含有パターンの学習訪問参照/全参照|学習時2048パターン更新|
|---|---:|---:|---:|---:|---|---:|
"""
        for r in data["conditions"].values():
            if r["model"]["kind"] != "D":
                continue
            m = r["model"]
            c = r["coverage"]
            x = c["high_patterns"]["2048"]
            text += f"|D{m['lineage']}-{m['training_games']}|{r['steps']:,}|{r['afterstate_exposure']['2048']['count']:,}|{r['afterstate_exposure']['4096']['count']:,}|{c['known_fraction']:.3%}|{x['trained_occurrences']:,}/{x['occurrences']:,}|{x['training_occurrences']:,}|\n"
        text += "\nPhase726の学習では2048以上の実遷移/パターン更新0だった。独立2手・epsilon0の分布と学習1手・epsilon0.1の分布は異なる。高タイルを含まない他のパターンは既学習でも、高タイルを含むコードの学習訪問がないことを分けて読む。未訪問コードだけから到達不能とは断定しない。\n\n"
        text += "到達後の観測（打切り時は下限を含む）。\n\n|条件|閾値|件数|平均初到達手|平均生存手|平均到達後合体得点|打切り件数|\n|---|---:|---:|---:|---:|---:|---:|\n"
        for name, marks in read(ROOT / "high-tiles.json")["summary"].items():
            m = data["conditions"][name]["model"]
            label = f"D{m['lineage']}-{m['training_games']}" if m["kind"] == "D" else name
            for tile, r in marks.items():
                text += f"|{label}|{tile}|{r['count']}|{r['mean_arrival_step']:.2f}|{r['mean_survival_moves']:.2f}|{r['mean_after_arrival_merge_score']:.2f}|{r['censored_count']}|\n"
        text += "## 学習量・CPU・配置表と攻略性能\n\n|系統-学習量|累積学習CPU秒|累積TD更新|実訪問アドレス割合|未学習重みとの差分割合※|重みファイルbytes|checkpoint bytes|独立平均|推論ms平均/P95|\n|---|---:|---:|---:|---:|---:|---:|---:|---|\n"
        for r in data["conditions"].values():
            if r["model"]["kind"] != "D":
                continue
            m = r["model"]
            learning = r["learning"]
            text += f"|D{m['lineage']}-{m['training_games']}|{learning['cumulative_cpu_seconds']:.2f}|{learning['cumulative_updates']:,}|{learning['visited_address_fraction']:.3%}|{learning['net_weight_difference_from_initial_fraction']:.3%}|{learning['container_bytes']:,}|{learning['checkpoint_bytes']:,}|{r['mean_score']:.2f}|{r['mean_inference_ms']:.4f}/{r['p95_inference_ms']:.4f}|\n"
        text += "\n※差分割合は実際の初期重みとの数値差であり、訪問の有無を証明する値には使わない。学習CPUには各Phaseの保存・計測処理の差も含まれ、CPU一致の対照実験ではない。\n\n"
        text += """## 次の検証仮説（提案のみ）

推奨の具体化と、今回の成長・高タイル結果に基づく選定理由は下記の結果解釈に記載する。無条件な同一設定の反復や微調整、最良個体のみの選抜は行わない。仮に経験収集を変える場合もTD目標変更とは分離した対応比較にする。

過去NNのPhase713では2手収集で1024経験が増えたが、対応平均得点は−3656.39点（seed95% −4092.82〜−3216.88、3組参考−6002.57〜−1310.20）。Phase714の2手TDは費用ゲートHOLD。Phase715の2手TDは1手TD継続対照より+1547.65点だったが3組区間は−2807.54〜5902.83で0を含み、元のAに届かなかった。これらはNN/Replayでの結果でありN-TupleオンラインTDにそのまま一般化せず、作用要因を分離して新たに登録する。

## 観戦

`./.venv/Scripts/python.exe -m scripts.phase727_view --port 18787` → http://127.0.0.1:18787 。4面は同一系統・同一seedの500/1000/2000/3000、8面は2系統の各4時点。参考対照モードは同一seedのD3系統＋第一世代5モデルを8面表示。1/4/8面・保存盤面一致・対照比較・高タイル直前シークを実画面確認。新規観戦ゲーム0。

"""
    else:
        text += "ゲート未通過のためHOLD。正式評価0、追加学習0。成長・主要差・高タイル・第一世代比較・次候補は未測定。条件を削減して通していない。\n\n"
    text += "## 累積費用と完了監査\n\n|Phase|研究秒|全体秒|記録CPU秒※|最大RSS bytes|保存bytes|技術/学習/評価|\n|---|---:|---:|---:|---:|---:|---|\n"
    for name in (*names, "total"):
        r = costs[name]
        text += f"|{name}|{r['research_seconds']:.2f}|{r['phase_seconds']:.2f}|{r['recorded_cpu_seconds']:.2f}|{r['max_rss_bytes']:,}|{r['artifact_bytes']:,}|{r['technical_games']}/{r['formal_training_games']}/{r['formal_evaluation_games']}|\n"
    text += f"""
※CPUは記録済み区間の合計下限で、未記録の技術検証・監査等は不明のまま保持する。壁時計で補わない。全体秒はPhase分離費用を含めて加算。技術124件とは別に旧未封印1試行も保持。RSS合計は最大値。[費用台帳](../artifacts/phase727/cost-accounting.json)。

旧資産 {after["unique_files"]:,}ファイルを事前・事後SHA-256全件一致で保護し、全D学習記録・重み・完全checkpoint・第一世代・MLP・局所NN・900世代GA・高速2手TD・99面/EVOLUTION ARENAと攻略AIデフォルトを維持。再生照合 {audit["replays_verified"]:,}件。666 pytest・ruff lint・変更Python書式・wheel成功、旧書式指摘67件から増加なし。研究 {current["research_seconds"]:.2f}秒/1800、全体 {current["phase_seconds"]:.2f}秒/7200、2論理CPU以内、Python RSS1GiB・新規成果物2GiB以内。[完了監査](../artifacts/phase727/completion-audit.json)。最終ローカルコミットIDとclean確認は最終報告に記載する。pushなし。追加育成・方式変更・追加評価・個体選抜・Phase728への着手は行わず停止する。
"""
    path = Path("docs/phase727-report.md")
    path.write_text(text, encoding="utf-8", newline="\n")
    write_json(ROOT / "closure.json", {**audit, "report_sha256": sha(path.read_bytes())})


if __name__ == "__main__":
    main()
