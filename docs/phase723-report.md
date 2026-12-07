# Phase 7.23 価値表現とTD方式の2×2要因分離実験

**技術検証・費用測定・予算判定を完了。開始ゲートはHOLD。正式学習0・独立評価0、正式モデル完成0/12。**

基準 `d8b59f7ec470d39711555b1f63114239516c071a`。条件削除、ゲーム数削減、optimizer変更、近似更新で通過させていない。
[事前登録](phase723-protocol.md) · [固定計画](../artifacts/phase723/plan.json) · [seed台帳](../artifacts/phase723/seed-ledger.json)

## 第一世代実装の確認と固定4条件

根拠はsrc/learning_2048_phase14/{mechanics,model}.py、learning_2048_phase61/{model,kernel}.py、learning_2048_phase610/expectimax_fast.py、scripts/phase719_learning.py、Phase7.22比較診断。第一世代は横4・縦4・2×2窓9の計17パターン、各16^4配置表、min(rank,15)、FP32、表値17個の和。窓間の重み共有・明示的な回転反転平均はない。V1元実装はゼロ表初期化で、固定第一世代5モデルにはV1学習・V2移行・追加学習の履歴がある。
歴史上のオンラインTDは、実出現後の1手maxを目標とし、毎操作、選択Afterstateの17アドレスにalpha×TD差/17、alpha=.1。学習時8192到達・自然終了を終端0とし、打切りはbootstrap。初回2048ボーナス4096の履歴がある。今回は重みも追加報酬も流用しない。

| 条件 | 価値表現 | 学習方式 | optimizer・更新 |
|---|---|---|---|
| A | 既存局所NN、共有72→16、272→64→1、18,705 FP32 | Replay・固定target | Adam .001、Huber δ1、batch128、16操作ごと |
| B | Aと同構造・対応初期重み一致 | 実遷移オンラインTD | 正規化半勾配alpha=.1、毎実操作、Replay/固定targetなし |
| C | 17×16^4=1,114,112 FP32、新規配置表 | Aと同じReplay・固定target | 完全に密な標準Adam、Aと同じloss・batch・頻度 |
| D | Cと同構造・対応初期重み一致 | Bと同じ数学的定義 | 17アドレスにalpha×TD/17、毎実操作 |

共通はAfterstate、合体報酬/1024、γ1、Neural-1相当epsilon=.1収集、最小方向indexの同点処理、タイル2/4確率.9/.1、自然終了または12,000手。A/CのFIFO50,000、warmup1,024、target500更新同期、Adam beta=.9/.999・eps1e-8・foreach=False。未参照パラメータの既存モーメントも通常のAdam通り処理した。
B/Dのtargetは実出現後のmax_a[r/1024+V_online(after_a)]、自然終端0。theta += .1 * TD * grad(V) / ||grad(V)||^2。Bは自動微分、Dは勾配17個が1なので既存表TDと同形になる。表の和は既存同様の倍精度蓄積、パラメータはFP32。丸め差を参照実装と検査した。
Dは歴史上の第一世代の完全再現ではない。新規一様[-.001,.001]初期化、報酬正規化、追加ボーナスなし、8192終端なし、epsilon=.1、決定論的同点処理が相違点。A/BはGlorot。表とNNで容量と初期価値分布が異なり、同一パラメータ数比較ではない。
全3対応組の初期化を確認し、A/B・C/Dのbyte一致、組間の相違、表アドレスと第一世代value関数の一致をinitialization-audit.jsonに保存。価値分布は静的な指数診断盤面上の値であり、ゲーム性能ではない。

## 技術試験と復元

31共通技術seed×4条件=124確定ゲームを保存し、全件の操作・出現・終了状態・最終乱数状態を再生照合した。技術用は1初期化で、正式の3対応組と別seed。正式seedは未実行で予約保存している。
最初のA12ゲームは999操作でwarmup未到達だったため、技術専用seedを追加登録した。次の検証ではReplayバッチ平均targetと単独終端targetを取り違えた判定を修正した。確定済み26ゲームは記録から状態を復元し、新規Gameとして再実行していない。未封印の1試行seedは再使用せず、全条件で除外した。したがって確定124ゲームに加え、消費済み未封印1試行がある。失敗起動の時間・ログも累積費用に含む。
| 条件 | 参照更新 | 最大誤差等 | 復元・安全性 |
|---|---|---|---|
| A | 既存FastLocalLearnerと3更新一致 | online/target重みbyte一致 | 32実遷移の継続一致・非有限値検出 |
| B | 独立半勾配参照＋手計算(.12,.06) | 最大重み差 0 | 32実遷移の継続一致・非有限値検出 |
| C | 独立アドレス・勾配集約・NumPy Adam 3更新 | 最大重み差 2.39e-09、momentも検査 | 32実遷移の継続一致・非有限値検出 |
| D | 独立半勾配参照＋手計算(.12,.06) | 最大重み差 3.64e-12 | 32実遷移の継続一致・非有限値検出 |

全4条件で実ファイルcheckpoint→新規learner復元後、重み・target・optimizer・Replay・RNGが一致した。499/500同期境界はカウンタを準備した独立unit fixtureで検査した（500回の実学習と主張しない）。終端target0、N-Tuple指数15以上のclip、初期化、非有限値拒否も確認した。探索の仮想遷移を実経験として学習していない。

## 費用実測と開始ゲート

以下は保存済み技術軌跡から検証ハーネスの参照計算・逐次状態比較を除いて再計測したcore費用。軌跡再生であり新しいゲームを開始していない。2手計測は各セルの技術軌跡全期間から決定論的64盤面を使用し、訪問盤面がセルで異なるので、時間差を表現だけの効果とみなさない。
| 条件 | core学習1ゲーム平均/P75秒 | 1更新平均ms | 2手平均/P95 ms | optimizer bytes | checkpoint bytes |
|---|---:|---:|---:|---:|---:|
| A | 0.04899/0.06167 | 7.1210 | 0.3706/0.9840 | 149664 | 404877 |
| B | 0.12448/0.14793 | 1.1631 | 0.3929/1.0196 | 0 | 95975 |
| C | 0.12561/0.16560 | 21.9330 | 0.1228/0.3075 | 8912900 | 11382562 |
| D | 0.01321/0.01515 | 0.0625 | 0.1862/0.5342 | 0 | 5508947 |

1更新時間は技術のobserve区間、coreゲーム時間はact＋observeを別測定しており単純な加算対象ではない。表のweightsは4,456,448 bytes、局所NNは74,820 bytes。CのAdam moment等は8,912,900 bytes、target・勾配は別。B/Dでは更新数=実操作数、A/Cではwarmup後16操作ごと。異なるlossや更新をそのまま性能の優劣とみなさない。

外挿はcore P75×2の軌跡伸長余裕×各条件1,500ゲーム。2倍は過去の局所学習での軌跡伸長（Bの165.511→323.244操作/ゲーム）を考慮した保守係数。評価は過去局所Neural-2最大平均731.5操作/ゲームを共通の費用参照として各600ゲームに適用した。旧モデルと新モデルの学習履歴・seedは異なり、これを新モデルの性能予測や評価結果とは扱わない。
checkpoint30秒、journal100秒、全再生・統計・安全停止180秒、事後hash実測前処理×1.4、最終監査600秒を確保した。
```json
{
  "passed": false,
  "checks": {
    "research": false,
    "whole_phase": false,
    "rss": true,
    "artifacts": true
  },
  "research_forecast_seconds": 2038.1477710905947,
  "phase_forecast_seconds": 7161.037033064954,
  "training_seconds": {
    "A": 185.0174999999581,
    "B": 443.80365003598854,
    "C": 496.79160000232514,
    "D": 45.45239999424666
  },
  "evaluation_seconds": {
    "A": 162.64879664668115,
    "B": 172.44175202058614,
    "C": 53.91475009264468,
    "D": 81.71632229818897
  },
  "evaluation_moves_per_game_reference": 731.5,
  "trajectory_growth_factor": 2,
  "checkpoint_reserve_seconds": 30.0,
  "journal_reserve_seconds": 100.0,
  "replay_statistics_safe_stop_seconds": 180.0,
  "hash_reserve_seconds": 2542.575,
  "final_audit_reserve_seconds": 600,
  "peak_measured_rss_bytes": 696373248,
  "artifact_forecast_bytes": 304354166,
  "formal_training_games": 6000,
  "formal_evaluation_games": 2400,
  "rule": "P75 core training x2 growth; mean2-step cost x historical local-Neural2 maximum mean moves; full counts, same optimizer",
  "scope": "Cost extrapolation, not performance prediction; validation overhead excluded from core game costs"
}
```

**研究2038.15秒 > 1,750秒、Phase7161.04秒 > 6,900秒でHOLD。**これは現実装とこの保守外挿での判定であり、任意の等価実装が必ず不可能という結論ではない。

## 正式性能・要因分析

| 条件 | 対応組0 | 対応組1 | 対応組2 | 2048/4096/8192正式到達件数 |
|---|---|---|---|---|
| A | 未学習・未評価 | 未学習・未評価 | 未学習・未評価 | 未測定 |
| B | 未学習・未評価 | 未学習・未評価 | 未学習・未評価 | 未測定 |
| C | 未学習・未評価 | 未学習・未評価 | 未学習・未評価 | 未測定 |
| D | 未学習・未評価 | 未学習・未評価 | 未学習・未評価 | 未測定 |

正式6,000学習、2,400独立評価、8,400正式ゲームの再生照合は未実施。正式性能・学習曲線・推論費用は未測定。技術31ゲームの得点を500ゲーム学習後の独立性能として代用しない。中央値・最高得点・最大タイル等の正式副次指標も未測定。
B−A、D−C、C−A、D−B、表現主効果[(C−A)+(D−B)]/2、方式主効果[(B−A)+(D−C)]/2、交互作用(D−C)−(B−A)は全て未測定で、0や有意差なしと解釈しない。
事前計画は主効果2項目＋交互作用の3比較にBonferroni98.333333% shared-seed bootstrap（20,000回）を適用し、独立3対応組を単位としたdf2区間を別報告することだった。正式データがないため区間は計算しない。

## 観戦と保存

既存EVOLUTION ARENAの部品を再利用し、1/4/8面と保存盤面一致を実画面検査した。8面は4条件×2つの技術seed、各行が共通seed。高タイル記録の到達直前seekも保存記録のみで行う。正式実験はHOLDと明示し、既存99面・過去アリーナの設定は変更していない。
起動: `.\.venv\Scripts\python.exe -m scripts.phase723_view --port 18783` → http://127.0.0.1:18783

![技術試験曲線：正式性能ではない](../artifacts/phase723/technical-curve.png)

## 次の推奨と制約

主研究方式の性能選定は保留する。技術用Dが安価であることだけでは正式500ゲームの優位性を主張できない。同一ゲーム数比較を予定しており、同一CPU時間比較ではない。500ゲーム自体の性能限界についても未確認。
次はA/Bの局所NN計算とCの密なAdamを、数学的に同じ更新を保つ範囲で費用改善できるか検証する案を推奨する。Cを単にSparseAdamへ置換するのは不可。過去に訪問したが現在batchにない重みのmoment減衰・重み更新と、global step・bias補正まで標準Adamと照合する必要がある。全4条件・3組・各500＋各200評価の数、alpha/optimizer/目標を維持した再ゲート案とし、無条件な学習率探索や条件削除で通過させない。実装改善やより大きな予算の利用には別の明示指示が必要で、今回は何も開始しない。

## 完了監査・実行費用

666テスト、ruff lint、変更Python書式、wheelを確認。旧資産は事前・事後全件SHA一致。技術検証の失敗起動を含め累積予算を保持した。HOLD経路の完了であり正式要因実験の完了を意味しない。
```json
{
  "baseline": "d8b59f7ec470d39711555b1f63114239516c071a",
  "status": "HOLD",
  "gate_passed": false,
  "formal_training_games": 0,
  "formal_evaluation_games": 0,
  "formal_models_completed": 0,
  "sealed_technical_games": 124,
  "discarded_unsealed_attempts": 1,
  "technical_replays_verified": 124,
  "research_seconds": 97.2039999999688,
  "phase_seconds": 3733.387925386429,
  "artifact_bytes": 72497262,
  "max_rss_bytes": 696373248,
  "tests": 666,
  "old_assets": {
    "unique_files": 634232,
    "additional_files": 1185,
    "manifest_sha256": "5f8e25f77d2fd0e11713075d689233f9b3e15346aff086aac63f5c6be3ff3cee",
    "unchanged": true
  },
  "recorded_technical_harness_failures": [
    "research-technical-continued-resources.json",
    "research-technical-resources.json"
  ],
  "push_performed": false,
  "next_phase_started": false,
  "stop_after_phase": true
}
```
