"""Render the HOLD report with verified Unicode text."""
# ruff: noqa: E501 -- fixed report prose.


def render(base, gate, current, total, protected):
    text = f"""# Phase 7.28 — 探索付き経験収集の比較：予算HOLD

基準コミット `{base}`。開始時の作業ツリーはclean。判定 **HOLD**。学習単独でも予算ゲートを通過しなかったため、方式I・IIとも開始しなかった。

正式追加学習0ゲーム、独立評価0ゲーム、新規凍結モデル0、完全最終checkpoint0。条件数・ゲーム数・設定を削減して通していない。独立攻略性能、主要B−A差、統計区間、高タイル経験の正式比較は**未測定**。

## 実際のTD目標と方策の分離

既存 `scripts/phase723_learning.py` のD分岐を確認した。実行afterstateをx、実タイル出現後の盤面をs、更新前重みをwとすると、

`y = max_legal_a [merge_score(s,a)/1024 + V_w(after(s,a))]`（終端は0）

`delta = y - V_w(x)`、各pの実アドレスを既存順序で `w[p,index(x,p)] += 0.1*delta/17`（FP32）とする。報酬とAfterstate価値は同じ目標用行動に対応し、両値は更新前の重みを参照する。実行した次行動には依存しない。目標生成の乱数消費もない。

A/Bは同じ既存 `observe()` を継承し、Aは既存 `act()` を直接再利用した。Bのみepsilon-greedyの貪欲行動を既存固定2手Expectimaxで選ぶ。Bは1手貪欲TDに対するオフポリシー学習であり、Aもepsilon行動と貪欲目標が異なる。2手TDではない。17表×65536、α0.1、γ1、epsilon0.1、報酬÷1024、合法手・同点・終端・確率分岐を維持した。同じ整数コードでもpが異なれば別パラメータであり、既存の17アドレスの更新順序を保った。仮想探索状態を実経験として更新しない。

## 引継ぎ・事前登録・技術検証

継続元3系統の3000ゲーム完全checkpointについて、重みSHA、step/update、行動・サンプリング・Python・NumPy・Torch・環境の全乱数状態を復元確認した。元ファイルは不変。[引継ぎ確認](../artifacts/phase728/handoff-audit.json)。

同一系統のA/Bは同じcheckpoint・同じ新規1000学習seed列を使う。過去の設定・登録・引継ぎ・seed台帳との重複0。新規共通200評価seedは予約のみ。全6モデル・追加6000ゲームを固定した。同一学習ゲーム数の比較であり、同一CPU予算の比較ではない。[事前登録](../artifacts/phase728/registration.json)。

主要差は同一系統B−A。A−元・B−元、到達率、高タイル経験、操作数・CPU・推論費用は副次。全条件の共通seed対応を保つ20000回bootstrap95%と独立3系統t(df2)参考95%を区別し、単一主要比較、副次は記述的・未調整とする。評価は元3モデル＋A/B各3モデルの計9モデル×200seed、固定2手、epsilon0、更新なし、12000手上限、自然終端/打切りを区別する。第一世代の追加評価は行わない。

技術検証6完了ゲーム（A/B各3）、費用計測6完了ゲーム（A/B各3）、深さ1/2それぞれ最大128手の無中断/32手再開対応試験を実施した。各技術ゲームの32手地点でも複製した1遷移の状態照合を行った。保存済み高タイル12盤面の独立確率参照、終端、更新式・乱数非消費が成功した。Aは全実操作で既存Dの行動・TD記録・更新重みがビット単位で一致した。技術12完了ゲームも操作・出現・得点・最終状態を再生照合した。正式seed不使用。部分試験・静的TD更新を正式経験には数えない。

初回の保存高タイル盤面検証では、タイル値を指数へ変換せずint8へ直接渡す不備で失敗した。修正後、保存済み6ゲームを読み戻し、完了済みゲームを再実行せずに残りの検証を完了した。失敗費用・ログも保持した。最初の技術試験はテストとの並行負荷・独立参照・全重み比較を含んだため、テスト終了後に別の予約seedで純粋な学習ループの費用を分離計測した。[技術確認](../artifacts/phase728/technical.json)、[費用計測](../artifacts/phase728/cost-probes.json)。

## 固定予算ゲート

各条件の費用計測で得た最大ゲーム長の2倍をゲーム長成長の参考とし、実学習ループ全壁時間/総操作から外挿した。行動選択・実遷移・TD・アドレス計測を含み、独立参照・全重み比較は計測ループに含めない。小標本とゲーム長成長を考慮した保守的外挿で、必ずこの費用になるという主張ではない。CPUは技術区間の実測を別記し、正式学習CPUの予測は壁時間による保守的上界として扱う。

|条件|実測平均操作|実測最大操作|外挿操作/ゲーム|外挿操作総数|行動秒/操作|TD秒/操作|3000学習ゲーム秒|
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for arm, row in gate["estimates"].items():
        text += f"|{arm}|{row['observed_mean_steps']:.2f}|{row['observed_max_steps']:.0f}|{row['forecast_steps_per_game']:.0f}|{row['forecast_operations']:,}|{row['behavior_seconds_per_step']:.7f}|{row['TD_seconds_per_step']:.7f}|{row['training_wall_seconds']:.2f}|\n"
    text += f"""
学習単独の研究外挿 **{gate["training_only_research_forecast_seconds"]:.2f}秒／1750秒**、Phase全体 **{gate["training_only_phase_forecast_seconds"]:.2f}秒／6900秒**。全実験は研究 {gate["full_research_forecast_seconds"]:.2f}秒、全体 {gate["full_phase_forecast_seconds"]:.2f}秒。評価1800ゲーム参考は {gate["evaluation1800_forecast_seconds"]:.2f}秒。保存・計測120秒、リプレイ/高タイル集計180秒、安全停止150秒、事後全件ハッシュ {gate["postflight_hash_seconds"]:.2f}秒、テスト/ビルド/監査600秒を計上した。

RSS予測750MB。保存容量の初期概算700MBは、技術テープ3072操作・545353bytesの実サイズ、15%余裕、6モデル/完全checkpoint、metadata/安全保存100MB、評価テープのゲーム長2倍から再外挿した。学習単独 **{gate["training_only_artifact_forecast_bytes"]:,}bytes**、評価込み **{gate["artifact_forecast_bytes"]:,}bytes**で2GiB以内だが、時間ゲートを通らない。初期判定を上書きせず、[容量台帳](../artifacts/phase728/storage-accounting.json) と [修正版ゲート](../artifacts/phase728/budget-gate-refined.json) を追加保存した。HOLDの結論は不変。正式学習結果を見る前の分岐である。

## 正式結果と引継ぎ

|条件|正式追加ゲーム|最終モデル/完全checkpoint|正式高タイル経験|独立攻略性能|
|---|---:|---|---|---|
|A0/A1/A2|各0|未作成|未測定|未測定|
|B0/B1/B2|各0|未作成|未測定|未測定|

学習曲線、到達率、Afterstate分布、更新/新規訪問/数値変更アドレス、高タイルTD誤差、生存操作、ゲーム・操作・CPU当たり経験は正式実験では未測定。技術試験の得点を独立性能とみなさない。元モデル/checkpointを維持し、学習途中の選抜・追加育成・設定変更を行っていない。

方式IIでもないためPhase729の実行引継ぎファイルは発行しない。評価条件・seedは登録に未使用のまま保持した。既存EVOLUTION ARENA/99面を維持し、観戦目的の新規ゲーム0。方式I未実施のため新規正式結果の観戦実画面確認は対象外。

## 費用・監査・残課題

今回の実績（完了監査時点）：研究 {current["research_seconds"]:.2f}/1800秒、全体 {current["phase_seconds"]:.2f}/7200秒、記録CPU {current["recorded_cpu_seconds"]:.2f}秒（技術12完了ゲーム区間のみ）、最大RSS {current["max_rss_bytes"]:,}bytes、新規保存 {current["artifact_bytes"]:,}bytes。最大2論理CPU・数値処理1スレッドで監視した。Phase723〜728累積：研究 {total["research_seconds"]:.2f}秒、全体 {total["phase_seconds"]:.2f}秒、記録CPU {total["recorded_cpu_seconds"]:.2f}秒。未記録CPUは不明のまま保持し、記録CPU合計は下限である。旧技術124ゲーム・旧未封印1試行と、今回12完了ゲーム・部分再開2組・静的検証を区別した。[累積費用](../artifacts/phase728/cost-accounting-final.json)。最終コミット後の時間・容量・clean・実行中プロセスは `runs/phase728/terminal-proof.json` に追加保存する。

旧資産 **{protected:,}ファイルの事前・事後SHA-256全件一致**。継続元3完全checkpoint不変。666pytest、ruff lint、変更書式、wheel成功。既存書式指摘67件から増加なし。既存攻略AIデフォルト・第一世代・GA・MLP・局所NN・全研究資産を維持し、旧資産削除・pushを行わない。[最終監査](../artifacts/phase728/completion-audit-final.json)。

最初の報告書生成時にPowerShellパイプ経由の文字コード変換で日本語が「?」へ置換されたため、Unicodeを保持する方法で修正した。数値・実験データは不変。初回報告のbytesは `runs/phase728/initial-report-encoding-error.md`、初回監査は上書きせず保持し、最終監査・報告ハッシュを追加保存した。

残課題は指定6000学習ゲームと独立評価の実施可能性の確保である。次回は条件を維持したまま、学習専用でも不足する計算予算の再設計を提案する。今回のHOLDからBの有効性を推測しない。過去Phase713では経験増加とNN性能悪化が併存し、Phase715の改善にも3系統の不確実性が残ったため、高タイル経験増加だけで採用を決めない。Phase7.28を停止し、追加学習・評価・設定変更・個体選抜・Phase729への自動着手は行わない。
"""
    assert "未測定" in text and "?" not in text.replace("「?」", "")
    return text
