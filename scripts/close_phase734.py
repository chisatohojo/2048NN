"""Seal preregistered nine-model comparison; no further games or learning."""

# ruff: noqa: E501
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase734_evaluate import verify
from scripts.phase734_guard import BASE, ROOT, RUN, phase_seconds, research_seconds


def interval(v):
    return "[" + ", ".join(f"{x:.2f}" for x in v) + "]"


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
    resources = {p.stem: read(p) for p in ROOT.glob("*-resources.json")}
    assert all(not r["stop_reason"] for r in resources.values())
    assert all(
        not r["returncode"] for n, r in resources.items() if not n.startswith(("quality", "view"))
    )
    gate = read(ROOT / "budget-gate.json")
    d = read(ROOT / "evaluation-results.json") if gate["passed"] else None
    if d:
        assert d["replays_verified"] == 1800 and d["common_start_boards"] == 200
        assert read(ROOT / "view-audit.json")["models"] == 9
        primary = d["comparisons"]["2-1"]["score"]
        success = primary["shared_seed95"][0] > 0 and all(x > 0 for x in primary["by_lineage"])
    else:
        success = False
    cpu = (
        (Store(RUN / "clock").load()[-1][1]["cpu_seconds"] + d["analysis_cpu_seconds"]) if d else 0
    )
    current = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "recorded_cpu_seconds": cpu,
        "cpu_scope": "Evaluation clock and analysis through saved statistics; other CPU unknown",
        "artifact_bytes": sum(
            p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file()
        ),
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources.values()),
        "technical_games": 0,
        "formal_training_games": 0,
        "formal_evaluation_games": 1800 if d else 0,
    }
    costs = read("artifacts/phase733/cost-accounting.json")
    costs.pop("total")
    terminal = read("runs/phase733/terminal-proof.json")
    for k in ("phase_seconds", "artifact_bytes"):
        costs["phase733"][k] = terminal[k]
    costs["phase734"] = current
    totals = {
        k: sum(r[k] for r in costs.values())
        for k in (
            "research_seconds",
            "phase_seconds",
            "recorded_cpu_seconds",
            "artifact_bytes",
            "technical_games",
            "formal_evaluation_games",
        )
    }
    totals["cpu_is_recorded_component_lower_bound"] = True
    costs["total"] = totals
    write_json(ROOT / "cost-accounting.json", costs)
    status = "SUCCESS" if success else "HOLD"
    audit = {
        "baseline": BASE,
        "status": "COMPLETE" if d else "HOLD",
        "experiment_decision": status,
        **current,
        "old_assets": after,
        "models_verified": 9,
        "replays_verified": 1800 if d else 0,
        "new_learning_games": 0,
        "new_diagnostic_games": 0,
        "source_quality_sha256": q["source_sha256"],
        "phase735_started": False,
        "push_performed": False,
    }
    assert (
        current["research_seconds"] < 1800
        and current["phase_seconds"] < 7200
        and current["artifact_bytes"] < 2 * 1024**3
        and current["max_rss_bytes"] < 1024**3
    )
    text = f"""# Phase 7.34 — 自己生成高タイル盤面カリキュラムの独立評価

基準 `{BASE}`。実験判定 **{status}**。追加学習・新規診断ゲーム各0、モデル更新0。全9モデルは通常初期盤面・登録済み共通200seed・固定2手Expectimax・epsilon0・更新なし・12000手上限。引継ぎ・全モデル/checkpoint SHA・取得プール各32件・評価seed未使用を確認した。[登録](../artifacts/phase734/registration.json)。

## エピソード数の整合

提示済み表の和は878+867+847+827+88+824+89+828+78=5326であり5318ではない。保存記録も5326件、完了5320＋部分6、技術試験は除外。差8件の実レコードは存在せず、表の合計計算による差である。全6モデル各300000実遷移・更新一致を、保存記録から確認した。再学習・ゲーム再実行はしていない。[照合](../artifacts/phase734/reconciliation.json)。

## 計算予算ゲート

評価1800ゲーム{gate["evaluation_seconds"]:.2f}秒、研究総外挿{gate["research_forecast_seconds"]:.2f}/1750秒、Phase総外挿{gate["phase_forecast_seconds"]:.2f}/6900秒。再生統計240・保存60・安全停止150秒、事後ハッシュ{gate["postflight_hash_seconds"]:.2f}秒、テスト/ビルド/監査600秒を含めた。RSS800MB・容量300MB。条件・ゲーム数を削減していない。[ゲート](../artifacts/phase734/budget-gate.json)。
"""
    if d:
        text += "\n## 全9モデル\n\n各200ゲーム。到達数/200と割合。Pは継続元A5000、Aは通常開始対照、Bはカリキュラム。stage_codeはP=0/A=1/B=2という識別子であり、学習ゲーム数ではない。\n\n|モデル|平均|中央値|最高|最大タイル|512|1024|2048|4096|8192|16384|平均操作|自然/打切り|推論ms平均/P95|節点数|\n|---|---:|---:|---:|---:|---|---|---|---|---|---|---:|---|---|---:|\n"
        for r in d["conditions"].values():
            m = r["model"]
            arr = "|".join(
                f"{r['arrivals'][str(t)]}/200 ({r['arrivals'][str(t)] / 2:.1f}%)"
                for t in (512, 1024, 2048, 4096, 8192, 16384)
            )
            text += f"|{m['arm']}{m['lineage']}|{r['mean_score']:.2f}|{r['median_score']}|{r['best_score']}|{r['maximum_tile']}|{arr}|{r['mean_moves']:.2f}|{r['natural_ends']}/{r['step_caps']}|{r['mean_inference_ms']:.4f}/{r['p95_inference_ms']:.4f}|{r['nodes']}|\n"
        text += "\n## 対応差と成功条件\n\n全条件・3系統で同じ共通seed添字を20000回再標本化する。独立学習反復は3組、600ゲームを600独立学習としない。3系統参考区間はseed集合固定の小標本t(df2)、共通seed区間は凍結モデル群に条件付けた評価変動であり、双方を同時に包含する区間ではない。単一主要比較B−A、副次比較は記述的・未調整。\n\n|比較|系統0差/seed95%|系統1差/seed95%|系統2差/seed95%|平均差|共通seed95%|3系統参考95%|\n|---|---|---|---|---:|---|---|\n"
        labels = {"2-1": "B-A（主要）", "1-0": "A-P", "2-0": "B-P"}
        for key, c in d["comparisons"].items():
            r = c["score"]
            cells = "|".join(
                f"{v:.2f} {interval(ci)}"
                for v, ci in zip(r["by_lineage"], r["per_lineage_seed95"], strict=True)
            )
            text += f"|{labels[key]}|{cells}|{r['mean']:.2f}|{interval(r['shared_seed95'])}|{interval(r['three_lineage_t95'])}|\n"
        text += f"\n成功条件は共通seed95%下限>0かつ全3系統の差が正。判定 **{status}**。高タイル経験増加だけで成功とはしていない。0到達やbootstrap[0,0]は到達不可能・真の確率0の証拠ではない。副次到達率差と区間は[evaluation-results.json](../artifacts/phase734/evaluation-results.json)。\n"
        text += "\n## 学習済み高タイル特徴の利用\n\n実行Afterstateだけを集計。仮想leaf全履歴は未保持のため未確認であり実経験と混ぜない。\n\n|モデル|タイル|含有参照|学習済み参照|新規学習参照|異なる新規学習アドレス利用数|平均V|\n|---|---:|---:|---:|---:|---:|---:|\n"
        for r in d["conditions"].values():
            m = r["model"]
            for tile, v in r["exact_contains_tile"].items():
                text += f"|{m['arm']}{m['lineage']}|{tile}|{v['references']}|{v['trained_references']}|{v['newly_trained_references']}|{v['distinct_newly_trained_used']}|{v['mean_value']}|\n"
        text += "\nB0/B1/B2が学習した2048含有新規6827/7146/5733アドレスのうち実評価で使われた数を上表に記録した。参照回数と異なる数を区別した。高タイル初到達番号・到達後生存・以後の合体得点は[high-tiles.json](../artifacts/phase734/high-tiles.json)、生存は到達例に条件付けた値で打切りを別記。経験と性能の関連だけで因果的媒介関係を確定しない。\n\n![性能](../artifacts/phase734/performance.png)\n"
        text += "\n## 学習安定性と費用の引継ぎ\n\n保存済みPhase733監視はA/Bとも予測値・TD規模増加、警告/停止/非有限値0。最終平均V約43.62〜46.68、絶対TD約1.50〜1.67、重み最大絶対値約16.56〜17.82で、Phase730の2手経験収集によるV約9千・重み約7〜8千とは区別する。警告0は長期安定性の保証ではない。開始方式別の値・TD集計と全分位点は[training-stability.json](../artifacts/phase734/training-stability.json)。値補正・更新・率変更はしていない。\n\n取得CPU41.11秒・学習CPU177.34秒を引継ぎ、取得費用を共通費用として一度だけ計上する。同一実遷移数比較であり同一CPU比較ではない。技術検証の未記録CPUは不明を維持する。\n"
        text += (
            "\n次は長期育成・独立系統追加・CPU予算一致の比較や4096段階拡張を別途検討する。今回の成功だけで一般的・長期的優位性は確定しない。\n"
            if success
            else "\n採用はHOLD。経験量の増加と通常開始攻略性能を分け、学習目標と実行方策の整合や実報酬n-step等の構造的改善を次の仮説として検討する。開始確率10%の微調整を無条件に繰り返さず、この結果だけでカリキュラム全般の無効性を確定しない。\n"
        )
        text += "\n観戦：`.venv/Scripts/python -m scripts.phase734_view --port 18794` → http://127.0.0.1:18794 。1/4/8面、同系統・同seedのP/A/B比較、4面では親を再掲、高タイル直前シーク。保存記録のみで追加観戦ゲーム0。[画面監査](../artifacts/phase734/view-audit.json)。\n"
    text += f"\n## 完了監査\n\n今回研究{current['research_seconds']:.2f}/1800秒、Phase{current['phase_seconds']:.2f}/7200秒、記録CPU{cpu:.2f}秒、最大RSS{current['max_rss_bytes']:,}bytes、新規保存{current['artifact_bytes']:,}bytes。今回休止0秒。累積費用台帳はPhase723以降を保持し未記録CPUを不明とした。[費用](../artifacts/phase734/cost-accounting.json)。旧資産{after['unique_files']:,}件SHA事前事後一致。全1800評価ゲームの操作・出現・得点・終状態を再生照合し、200seedの初期盤面一致を確認。666pytest、最終ソースSHA一致のruff・変更書式・wheel成功。既存書式指摘67件増加なし。既存全モデル・checkpoint・プール・99面/EVOLUTION ARENA・既定AIを維持。追加学習・新規診断ゲーム・追加評価・個体選抜・pushなし、Phase734で停止しPhase735へ着手しない。最終コミットID・clean・稼働なし・時間は `runs/phase734/terminal-proof.json` に保存する。\n"
    report = Path("docs/phase734-report.md")
    report.write_text(text, encoding="utf8", newline="\n")
    write_json(ROOT / "completion-audit.json", {**audit, "report_sha256": sha(report.read_bytes())})


if __name__ == "__main__":
    main()
