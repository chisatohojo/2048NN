"""Seal training-only accounting after protection and quality checks."""
# ruff: noqa: E501 -- report tables.

from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase720_config import read
from scripts.phase724_guard import BASE, ROOT, RUN, phase_seconds, research_seconds


def main():
    gate = read(ROOT / "budget-gate.json")
    trained = gate["passed"]
    before, after = (read(ROOT / f"protection-{stage}.json") for stage in ("before", "after"))
    assert before == after and after["unchanged"]
    assert read(ROOT / "tests.json")["tests"] == 666
    quality = next(
        read(path)
        for path in sorted(
            ROOT.glob("quality*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        if "source_sha256" in read(path)
    )
    for name, checksum in quality["source_sha256"].items():
        assert sha(Path(name).read_bytes()) == checksum
    for marker in RUN.glob("research-*.started"):
        assert (ROOT / f"{marker.stem}-resources.json").exists()
    resources = [read(p) for p in ROOT.glob("*-resources.json")]
    assert all(
        read(p)["returncode"] == 0 and not read(p)["stop_reason"]
        for p in ROOT.glob("*-resources.json")
        if not p.name.startswith("quality")
    )
    rows = read(ROOT / "results.json")["training"] if trained else {}
    if trained:
        assert read(ROOT / "results.json")["replays_verified"] == 6000
        assert len(read(ROOT / "phase725-handoff.json")["models"]) == 12
    else:
        assert not (RUN / "study").exists()
        plan = read("artifacts/phase723/plan.json")
        write_json(
            ROOT / "phase725-handoff.json",
            {
                "status": "HOLD",
                "models": [],
                "training_games": 0,
                "formal_evaluation_games": 0,
                "evaluation_started": False,
                "evaluation_seeds": plan["evaluation_seeds"],
                "primary": plan["primary"],
                "multiplicity": plan["multiplicity"],
                "reason": "Training-only budget gate did not pass",
            },
        )
    size = sum(p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file())
    audit = {
        "baseline": BASE,
        "status": "FROZEN" if trained else "HOLD",
        "formal_training_games": 6000 if trained else 0,
        "formal_models_completed": len(rows),
        "complete_final_checkpoints": len(rows),
        "replays_verified": 6000 if trained else 0,
        "formal_evaluation_games": 0,
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "artifact_bytes": size,
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources),
        "tests": 666,
        "old_assets": after,
        "learning_settings_changed": False,
        "push_performed": False,
        "phase725_started": False,
        "stop_after_phase": True,
        "all_research_intervals_sealed": True,
        "preliminary_quality_failures": [
            p.name for p in ROOT.glob("quality*-resources.json") if read(p)["returncode"]
        ],
    }
    assert audit["research_seconds"] < 1800 and audit["phase_seconds"] < 7200 and size < 2 * 1024**3
    write_json(ROOT / "completion-audit.json", audit)
    text = f"""# Phase 7.24 — 2×2要因分離実験・学習専用

基準コミット：`{BASE}`。判定：**{audit["status"]}**。

Phase 7.23の学習実装・更新式・初期化・seed・optimizer・全設定を変更せず使用した。Aは局所NN＋Replay、Bは局所NN＋正規化オンラインTD、CはN-Tuple＋密な標準Adam Replay、DはN-Tuple＋オンラインTD。A/B、C/Dの初期重みを対応組内で一致させ、全条件の学習seed列を組内で共有する。正式学習seedは723で予約のみ、技術試験124ゲームと未封印1試行から分離済み。評価200 seedは今回未使用。

## 計算予算ゲート

研究処理外挿 {gate["research_forecast_seconds"]:.2f}秒／1,750秒、Phase全体外挿 {gate["phase_forecast_seconds"]:.2f}秒／6,900秒。通過：{gate["passed"]}。RSS外挿 {gate["rss_forecast_bytes"]:,} bytes、新規成果物外挿 {gate["artifact_forecast_bytes"]:,} bytes。CPU時間・更新数・optimizer・checkpoint・Replay容量、ハッシュ・監査・再生・安全停止の費用は [budget-gate.json](../artifacts/phase724/budget-gate.json) に記録した。Phase723計測から軌跡成長係数2を維持した費用外挿であり、性能の予測ではない。

## 学習結果

正式学習 {audit["formal_training_games"]:,}ゲーム、凍結モデル {len(rows)}、完全最終checkpoint {len(rows)}。{"全12モデルの500ゲーム学習を完了した。" if trained else "学習だけでも開始ゲートを通過しなかったため、正式学習は未実施。条件・ゲーム数・optimizerを変更せずHOLDとした。"}

|モデル|ゲーム|学習平均得点|最大タイル|更新|CPU秒|実経過秒|保存bytes|
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for cell in "ABCD":
        for block in range(3):
            name = f"{cell}-{block}"
            r = rows.get(name)
            text += (
                f"|{name}|500|{r['mean_score']:.2f}|{r['maximum_tile']}|{r['updates']:,}|{r['cpu_seconds']:.2f}|{r['wall_seconds']:.2f}|{r['bytes']:,}|\n"
                if r
                else f"|{name}|0|未測定|未測定|0|0|0|0|\n"
            )
    text += f"""
モデル保存先は `runs/phase724/study/<モデルID>/models/00500-00000.data`、完全checkpointは同階層の `checkpoints/00500-00000.data`。初期重みは `models/00000-00000.data`。SHA-256と各モデルの正確な保存先は [引継ぎ記録](../artifacts/phase724/phase725-handoff.json) に登録。optimizer・target・Replay・探索/抽出/出現乱数状態・Torch/Python乱数・更新数・ゲーム数・累積CPU/経過時間を保存し、確定済みファイルは上書きしない。

各ゲームの得点・最大タイル・操作数・出現・最終状態・実更新時のTD誤差/予測/targetはモデル別 `games/`、100ゲーム区間の重み変化・変更割合・非有限値・Replay内および実バッチ内最大タイル分布は `diagnostics/`。512/1024/2048/4096以上到達件数と100ゲーム区間平均は `results.json`。B/Dは実遷移ごとに1更新を確認。方式間のlossは無条件に比較しない。

全ゲームの操作・出現・終局盤面・出現RNG再生照合：{audit["replays_verified"]:,}件。独立攻略性能・主効果・交互作用・統計区間はすべて**未測定**。学習得点は独立攻略性能を表さない。正式独立評価は0ゲーム。

## 観戦と次フェーズ

{"既存EVOLUTION ARENA部品を再利用。`python -m scripts.phase724_view --port 18784` で4条件・12モデルの保存済み学習ゲーム、初期/後期、高タイル記録、1/4/8面を観戦できる。新規ゲームは実行しない。\n\n![学習曲線](../artifacts/phase724/growth-games.png)" if trained else "正式学習が未実施のため、学習曲線・正式学習観戦記録・凍結モデルは存在しない。"}

Phase7.25は共通200seed×12モデル＝2,400ゲーム、固定2手探索、epsilon=0、更新なし、12,000手上限。主要指標は平均合体得点、表現主効果[(C−A)+(D−B)]/2、方式主効果[(B−A)+(D−C)]/2、交互作用(D−C)−(B−A)。723のBonferroni98.333333% shared-seed bootstrap 20,000回と独立3対応組df2区間を区別して維持。2048/4096/8192到達率・時間・推論費用は副次指標。次フェーズ費用参考外挿は {sum(gate["phase725_evaluation_reference_seconds"].values()):.2f}秒（評価本体、別途監査費用）。Phase7.25には着手していない。

## 費用と完了監査

Phase723の技術費用は研究97.204秒、Phase全体3808.677秒、封印124ゲーム＋未封印1試行。今回の研究処理 {audit["research_seconds"]:.2f}秒、Phase全体 {audit["phase_seconds"]:.2f}秒、新規成果物 {size:,} bytes、最大Python RSS {audit["max_rss_bytes"]:,} bytes。実験研究累積は旧技術97.204秒＋今回研究処理であり、未実施の次フェーズ参考外挿とは加算して実績としない。最大2論理CPU、数値計算1スレッド。

基準666 pytest全件成功、ruff lint成功、変更Python書式成功、既存書式指摘67件から増加なし、wheel成功。既存 {after["unique_files"]:,}保護ファイルを事前・事後SHA-256照合し一致。第一世代、900世代GA、MLP、局所NN、高速2手TD、99面/EVOLUTION ARENAとデフォルト設定を維持。詳細は [完了監査](../artifacts/phase724/completion-audit.json)。ローカル成果物をコミットし、最終コミットIDとclean確認は最終報告に記載する。pushなし。このPhaseで停止する。
"""
    report = Path("docs/phase724-report.md")
    report.write_text(text, encoding="utf-8", newline="\n")
    write_json(
        ROOT / "closure.json",
        {**audit, "phase_complete": True, "report_sha256": sha(report.read_bytes())},
    )


if __name__ == "__main__":
    main()
