# Phase 7.22 第一世代・局所特徴型の比較診断

基準 `f63d1ff7db53cf71e46c56df06e23cd7e968cc21`。新規学習0・新規ゲーム評価0。保存9,000学習＋2,800評価のみ再生。
結果を知った後の探索的診断。Phase7.21共通200 seedは診断使用済みとregistration.jsonに台帳化し、将来の未使用確認評価に再利用しない。
[方法と未確認事項](phase722-methods.md) · [具体的な保存盤面](phase722-examples.md) · [実装比較](phase722-implementation.md)

## 実装・規模

| 項目 | 第一世代固定5モデル | 局所特徴型 |
|---|---|---|
| 入力・高タイル | int8指数、アドレスはmin(rank,15)、16進4桁 | int8指数、min(rank,17)、4位置×18 one-hot |
| 配置識別 | 17パターン別の完全4セル配置表 | 4位置埋込みの和→tanh16、全17窓を連結 |
| パターン | 横4・縦4・2×2窓9 | 同じセル集合、順序は2×2・横・縦 |
| 共有・対称性 | 窓ごとに別表、回転反転の明示平均なし | 第一層を全窓で共有、第二層は窓位置を区別。明示対称平均なし |
| 容量 | 17×16^4=1,114,112 FP32、4,456,448 bytes | 72→16、272→64→1、18,705 FP32、74,820 bytes |
| 集約 | 17表のスカラー和 | tanh局所特徴→tanh64→線形1 |
| 実使用範囲 | 標本での参照は4セル指数0〜13。非ゼロ重み数をJSON保存。非ゼロは訪問の証明ではない | 標本で活性化した入力だけを参照。高指数列は学習で未訪問になり得る |
| 初期値 | V1の3,000ゲーム学習済み表からV2への決定論的移行後に追加TD | 独立Glorot一様初期化、bias=0 |
| Afterstate | 操作後・タイル出現前 | 同左 |
| 報酬・γ | 生合体得点、初回2048で4096加算、γ=1 | 合体得点/1024、追加報酬なし、γ=1 |
| TD目標 | 実出現後でmax(次の報酬+オンライン表値)、終端0 | 実出現後でmax(次の報酬/1024+固定target値)、終端0 |
| 方策 | 1手貪欲・同点乱択。Aは通常開始100%。評価は2手 | 学習Neural-1 epsilon=.1、評価Neural-2 epsilon=0 |
| 更新 | 毎操作、選択Afterstateの17アドレスにalpha×TD差/17、alpha=.1 | 16操作ごと128件、Huber δ=1、Adam .001、全層の勾配 |
| バッファ・target | バッファなし、固定targetなし | FIFO50,000、warmup1,024、500更新ごと同期 |
| off-policy | 貪欲max目標。実経験に依存 | epsilon収集＋過去経験＋max target、off-policy |
| 終端・打切り | 学習8192到達または自然終了で0、4,000手打切りはbootstrap | 自然終了0、上限12,000。対象記録の終了は保存ログで照合 |
| 既知学習規模 | 各V1 3,000ゲーム由来＋V2各100万更新。全履歴の正確な総ゲーム・総CPUは不明 | 各3,000ゲーム、3系統合計9,000ゲーム・143,660更新 |
| 費用の記録 | Phase6.3全15セル計1,500万更新・10,887episodes・109.266秒。A5モデル単独の総費用とは異なる | Phase7.20 CPU589.97秒・学習wall635.95秒 |


第一世代の約59.56倍の表容量、100万追加TD更新、初回到達報酬、移行済み初期値を混同しない。単に第一世代値を1024で割っても純粋な残り合体得点価値とは一致しないため、クロス方式の価値の良否は数値大小で決めない。
観測最大8192は両方式の指数表現上限内であり、上限クリップだけで今回の差は説明できない。

## 訪問・経験

![最大タイル別訪問分布](../artifacts/phase722/visit-distribution.png)
Afterstate全訪問をゲーム単位で順に復元し、全盤面一括展開なし。最大指数別、空き数、合法手数、タイル個数、17パターン頻度・カバー率をexperience.jsonに保存。
| 記録群 | games | Afterstate数 | ≥1024盤面 | ≥2048盤面 | 平均パターンカバー率 |
|---|---:|---:|---:|---:|---:|
| training/phase720-local-a/1 | 1000 | 220500 | 625 | 0 | 4.887280% |
| training/phase720-local-a/2 | 1000 | 279123 | 643 | 0 | 5.257504% |
| training/phase720-local-a/3 | 1000 | 291790 | 2258 | 0 | 5.601280% |
| training/phase720-local-b/1 | 1000 | 165511 | 0 | 0 | 4.172270% |
| training/phase720-local-b/2 | 1000 | 313149 | 4680 | 0 | 6.035665% |
| training/phase720-local-b/3 | 1000 | 323244 | 4471 | 0 | 6.102067% |
| training/phase720-local-c/1 | 1000 | 179892 | 193 | 0 | 4.030445% |
| training/phase720-local-c/2 | 1000 | 259203 | 353 | 0 | 5.044795% |
| training/phase720-local-c/3 | 1000 | 269182 | 724 | 0 | 5.313427% |
| evaluation/legacy-0/0 | 200 | 459037 | 339733 | 242286 | 4.665660% |
| evaluation/legacy-1/0 | 200 | 504384 | 384028 | 297992 | 4.475701% |
| evaluation/legacy-2/0 | 200 | 462590 | 342664 | 255464 | 4.570232% |
| evaluation/legacy-3/0 | 200 | 486121 | 365842 | 276973 | 4.476934% |
| evaluation/legacy-4/0 | 200 | 515502 | 407017 | 301143 | 4.656022% |
| evaluation/phase720-local-a-games-1000/0 | 200 | 135335 | 38549 | 1699 | 6.319540% |
| evaluation/phase720-local-a-games-2000/0 | 200 | 126646 | 31394 | 384 | 5.846378% |
| evaluation/phase720-local-a-games-3000/0 | 200 | 131967 | 37908 | 688 | 6.372437% |
| evaluation/phase720-local-b-games-1000/0 | 200 | 134012 | 36249 | 1093 | 6.345764% |
| evaluation/phase720-local-b-games-2000/0 | 200 | 146300 | 49112 | 2973 | 6.824753% |
| evaluation/phase720-local-b-games-3000/0 | 200 | 145110 | 49452 | 5352 | 6.850922% |
| evaluation/phase720-local-c-games-1000/0 | 200 | 124521 | 29727 | 133 | 5.940293% |
| evaluation/phase720-local-c-games-2000/0 | 200 | 129326 | 34443 | 166 | 6.198672% |
| evaluation/phase720-local-c-games-3000/0 | 200 | 116688 | 25622 | 354 | 5.708756% |

最終FIFOと実際のバッチは全履歴とは別集計。全checkpointでバッファ実体とsampling RNGを一致確認した。実バッチの盤面を同じサンプリング順で復元し、更新は実行していない。高タイル経験不足は支持し得るが、それだけを性能差の原因とは断定しない。

| 系統 | 最終FIFO件数/≥1024 | 実TDバッチ件数/≥1024 |
|---|---:|---:|
| A | 50000 / 336 | 6323200 / 27248 |
| B | 50000 / 229 | 6407168 / 72169 |
| C | 50000 / 107 | 5658112 / 9959 |

## 凍結モデル・価値・表現

固定層別標本256盤面。由来、系統、学習時点、最大タイル、空き数、合法手数、seed、手番号と全合法手を保存。無条件の全訪問割合ではない。
実測継続得点=最終得点−当該Afterstateを生成した直後の累積得点。即時合体報酬は二重加算しない。実現方策・乱数に依存し、最適価値・反実仮想行動価値とは扱わない。
学習は1手max TD、保存評価軌跡は2手探索などの方策から得た実現値である。由来別MAEもcomparison.jsonに分離し、他方策の実現継続得点を唯一の正解とはみなさない。
固定標本の最大指数分類は操作前盤面に基づく。行動順位の同点は比較用に方向indexの小さい順であり、第一世代の実ゲームでの同点乱択とは区別する。
| 凍結モデル | 継続MAE | RMSE | bias | Spearman | 飽和率 | 初期重みからL2 | 1/2手不一致 |
|---|---:|---:|---:|---:|---:|---:|---:|
| phase720-local-a-games-0 | 5.7643 | 12.6261 | -5.6318 | 0.0700 | 0.000% | 0.0000 | 50.391% |
| phase720-local-a-games-1000 | 5.3547 | 12.1365 | -4.6943 | 0.4154 | 0.000% | 11.6147 | 54.688% |
| phase720-local-a-games-2000 | 5.4389 | 11.8735 | -4.1975 | 0.5064 | 1.081% | 20.3284 | 49.219% |
| phase720-local-a-games-3000 | 5.5604 | 11.6502 | -3.6212 | 0.5013 | 2.759% | 26.7847 | 45.703% |
| phase720-local-b-games-0 | 5.9536 | 12.7615 | -5.8943 | -0.0037 | 0.000% | 0.0000 | 56.250% |
| phase720-local-b-games-1000 | 5.3842 | 12.2819 | -5.0087 | 0.3944 | 0.000% | 8.0338 | 48.438% |
| phase720-local-b-games-2000 | 5.3915 | 12.0074 | -4.4470 | 0.4362 | 1.787% | 18.3679 | 43.750% |
| phase720-local-b-games-3000 | 5.4884 | 11.6702 | -3.6839 | 0.4871 | 3.777% | 23.9704 | 50.391% |
| phase720-local-c-games-0 | 5.7141 | 12.5945 | -5.5162 | 0.0355 | 0.000% | 0.0000 | 54.297% |
| phase720-local-c-games-1000 | 5.3634 | 12.1867 | -4.8593 | 0.4508 | 0.000% | 9.0626 | 48.438% |
| phase720-local-c-games-2000 | 5.3994 | 11.9142 | -4.2681 | 0.5007 | 0.201% | 17.5883 | 53.906% |
| phase720-local-c-games-3000 | 5.4842 | 11.6573 | -3.6672 | 0.5478 | 2.960% | 22.9948 | 50.391% |

局所特徴の出力分布、相関、隣接標本パターン間距離、異配置で距離<0.1となる具体例をcomparison.jsonに保存。近接例0組。全組合せの衝突率ではない。単一セル指数+1の仮想盤面は技術診断だけに使用し、新規ゲームとして実行していない。
保存TDのHuber loss・TD絶対誤差・予測・target・勾配ノルムは系統×1,000ゲーム区間ごとにexperience.json、凍結onlineと同期時点targetによる固定標本のTD差はcomparison.jsonに別保存。TDへの適合、実現継続得点への適合、攻略性能の三つは別物である。
異なる局所配置の隣接標本対は全12モデル合計47472対。距離<0.1は0対だった。全配置対の衝突検査ではない。global-representation.jsonには各モデルの近い異配置5例と64次元全体層の出力・飽和率を保存した。
| モデル | 全体tanh64の強い飽和率 |
|---|---:|
| phase720-local-a-games-0 | 0.000% |
| phase720-local-a-games-1000 | 29.474% |
| phase720-local-a-games-2000 | 41.132% |
| phase720-local-a-games-3000 | 48.242% |
| phase720-local-b-games-0 | 0.000% |
| phase720-local-b-games-1000 | 11.542% |
| phase720-local-b-games-2000 | 30.176% |
| phase720-local-b-games-3000 | 32.593% |
| phase720-local-c-games-0 | 0.000% |
| phase720-local-c-games-1000 | 13.696% |
| phase720-local-c-games-2000 | 28.711% |
| phase720-local-c-games-3000 | 36.682% |

| 系統/完了ゲーム | 当該1000ゲームのTDバッチ1024件数/全件 | 時点FIFOの1024件数/全件 |
|---|---:|---:|
| phase720-local-a/1000 | 2337/1755904 | 493/50000 |
| phase720-local-a/2000 | 7640/2232960 | 79/50000 |
| phase720-local-a/3000 | 17271/2334336 | 336/50000 |
| phase720-local-b/1000 | 0/1315968 | 0/50000 |
| phase720-local-b/2000 | 34160/2505216 | 925/50000 |
| phase720-local-b/3000 | 38009/2585984 | 229/50000 |
| phase720-local-c/1000 | 352/1431040 | 193/50000 |
| phase720-local-c/2000 | 4005/2073600 | 0/50000 |
| phase720-local-c/3000 | 5602/2153472 | 107/50000 |

![継続価値誤差](../artifacts/phase722/value-errors.png)

## 同一盤面の行動・費用

![同一盤面の行動不一致](../artifacts/phase722/action-disagreement.png)
comparison.jsonのactionsには即時報酬、全合法手の1手・2手評価、順位、最良手と次点差を保存。action-disagreement.jsonは最大指数別に第一世代5モデルのpluralityとの差を記録。第一世代を真の最適方策とは扱わない。
| モデル | encode μs | 価値 μs | 枝生成 μs | 葉評価 μs | 集約 μs | 1手平均/P95 μs | 2手平均/P95 μs |
|---|---:|---:|---:|---:|---:|---:|---:|
| phase720-local-a-games-0 | 1.59 | 22.58 | 60.21 | 167.57 | 12.21 | 28.46/37.79 | 249.02/609.51 |
| phase720-local-a-games-1000 | 1.90 | 24.41 | 58.68 | 165.90 | 11.88 | 27.68/35.16 | 244.97/603.38 |
| phase720-local-a-games-2000 | 2.16 | 21.18 | 62.73 | 163.31 | 11.26 | 27.42/33.40 | 238.65/588.56 |
| phase720-local-a-games-3000 | 1.71 | 21.95 | 61.18 | 178.27 | 11.56 | 27.60/35.83 | 237.70/593.63 |
| phase720-local-b-games-0 | 1.97 | 22.91 | 58.72 | 170.99 | 12.24 | 28.91/39.36 | 246.06/604.22 |
| phase720-local-b-games-1000 | 1.85 | 22.94 | 59.98 | 164.35 | 11.67 | 29.41/36.66 | 242.87/598.36 |
| phase720-local-b-games-2000 | 1.80 | 22.50 | 58.84 | 165.42 | 11.44 | 27.45/35.47 | 238.01/595.53 |
| phase720-local-b-games-3000 | 1.79 | 22.61 | 59.73 | 168.74 | 11.53 | 28.18/40.70 | 243.24/594.59 |
| phase720-local-c-games-0 | 2.28 | 26.12 | 66.29 | 177.45 | 13.71 | 33.26/47.80 | 260.93/655.73 |
| phase720-local-c-games-1000 | 1.82 | 21.66 | 62.23 | 176.59 | 12.17 | 29.02/37.97 | 250.38/605.08 |
| phase720-local-c-games-2000 | 1.84 | 25.09 | 61.79 | 174.58 | 12.24 | 29.27/39.70 | 257.88/633.68 |
| phase720-local-c-games-3000 | 2.55 | 23.56 | 59.75 | 165.47 | 11.52 | 27.79/38.10 | 249.90/603.96 |
| runs/phase63-main/model-0/A/checkpoint-1000000.npz | 1.08 | 4.63 | 62.67 | 61.85 | 14.82 | 17.61/28.46 | 80.89/202.76 |
| runs/phase63-main/model-1/A/checkpoint-1000000.npz | 0.86 | 3.67 | 63.10 | 61.57 | 11.21 | 15.98/21.03 | 74.73/192.00 |
| runs/phase63-main/model-2/A/checkpoint-1000000.npz | 0.92 | 3.54 | 60.96 | 57.19 | 11.17 | 15.20/21.00 | 76.02/196.37 |
| runs/phase63-main/model-3/A/checkpoint-1000000.npz | 0.85 | 3.53 | 60.78 | 52.97 | 10.94 | 14.53/18.96 | 73.65/187.40 |
| runs/phase63-main/model-4/A/checkpoint-1000000.npz | 0.85 | 4.04 | 58.55 | 54.18 | 15.06 | 15.19/18.26 | 72.65/193.56 |

branch/leaf/aggregation measured via common materialized diagnostic pipeline; legacy native fused two-step timed separately, components not additive
局所encodeは診断用pattern_ids、第一世代encodeはaddresses。native推論では融合があり、内訳の単純加算や共通診断パイプラインのPython呼出し費用をnative費用とは解釈しない。高速化は行っていない。

## 系統差・支持範囲と限界

学習Afterstate全2,301,594件中、1024以上は13,947件、2048以上は0件だった。この観測は高タイルでの経験不足を支持するが、報酬・目標・容量・既学習量が同時に異なる第一世代との差の単独原因は同定しない。
全12局所凍結モデルの固定標本値が有限であることはTrue。有限性だけで正しい価値推定とは判断しない。
1024訪問はA3,526件・B9,151件・C1,270件。実TDバッチではA27,248件・B72,169件・C9,959件。Bには高タイル経験が多いという関連がある一方、更新回数もA49,400・B50,056・C44,204と異なる。3,000時点の全体層飽和率はA48.24%・B32.59%・C36.68%。共有局所層の飽和は2.76%・3.78%・2.96%で、共有局所層の全面的な崩壊は今回の標本では支持されない。
指数11〜17の第一層埋込みは全系統・全学習時点で初期値との差0。学習Afterstateにも実バッチにも2048以上がないことと一致する。ただし共有bias・後段層は変わるため、高タイルでの最終価値が未学習初期値のままという意味ではない。
3,000時点の固定標本TD絶対誤差平均はA0.399・B0.324・C0.358（得点/1024）。実現継続得点とのbiasは学習由来で約+1.1〜+1.25、局所評価由来で約-3.28〜-3.47、第一世代評価由来で約-16.43〜-16.47。Bの全体MAEはA/Cと大差がなく、TD適合が良いだけで攻略性能差を説明できない。
Bの2048到達増加はPhase7.21の観測であり、学習訪問・実バッチ・TD・表現指標をA/Cと同じ規則で報告した。3系統しかなく、結果判明後の比較なのでBの特性を原因として特定できない。Bの選抜・追加学習は行わない。学習分布と2手評価分布のずれ、未訪問パターン、構造・学習目標・既学習規模の交絡が診断対象。表現の類似だけで性能差の原因と断定せず、既存7.12のMLP診断を局所型へ自動外挿しない。
2048到達後の生存手数は保存済み初回到達から集計しhigh-tile-survival.jsonに保存。件数が異なる条件付き統計であり、到達しなかったゲームの反実仮想生存を示さない。

## Phase7.23設計（提案のみ）

推奨はDの要因分離。Aの配置表＋NN融合は約4.46MBの直接スカラー表から開始すると配置識別を保てるが、16次元embedding全表では約71.3MB、Adam等でさらに増える。Cの4位置因子化は約74KBで安価だが、現在と同じ加法ボトルネックを残す可能性がある。Bだけの学習方式変更は容量交絡を分離しないため、まずDで同一初期条件・報酬・予算を揃える。
```json
{
  "recommendation": "D: representation x update-mechanism factorial from random initialization",
  "hypothesis": "direct pattern identity and online bootstrapping may separately alter high-tile generalization",
  "representation": {
    "table": "17 x 16^4 random near-zero FP32 lookup, sum",
    "local": "unchanged 72->16 / 272->64->1"
  },
  "algorithms": {
    "replay": "fixed target/FIFO/Huber Adam as current; table sparse gradient equivalent",
    "online": "one real afterstate transition, immediate online max TD, no replay/target; TD semigradient with declared fixed normalization"
  },
  "online_update_specification": "alpha=.1 normalized semigradient TD: theta += alpha*delta*gradient/max(||gradient||^2,1e-12); table gradient has17 ones so reduces to alpha*delta/17 per address. No Adam, no target, no replay",
  "table_initialization": "independent uniform[-.001,.001], fixed seed per block; local unchanged Glorot; all start from new initialization",
  "optimizer_interpretation": "algorithm factor is an update-system package, not an isolated test of target lag alone",
  "controls": "2x2, raw-score/1024, gamma1, no tile bonus, epsilon.1, identical start/continuation rules; never import trained legacy weights",
  "independent_initializations": 3,
  "games_per_cell": 500,
  "total_training_games": 6000,
  "new_common_evaluation_seeds": 200,
  "evaluation_games": 2400,
  "evaluation": "fixed 2-step epsilon0; same 12000 cap; complete record and replay",
  "primary": "paired representation main effect averaged over update conditions; separately report interaction and each of three initialization blocks",
  "secondary": [
    "2048 and4096 counts/rates",
    "mean/P95 inference",
    "experience high-tile coverage"
  ],
  "uncertainty": "20000 shared-seed bootstrap plus separate df2 block interval; no board pseudoreplication",
  "memory_estimate": {
    "table_weights_bytes": 4456448,
    "table_online_target_adam_bytes_approx": 17825792,
    "local_weights_bytes": 74820,
    "factorized_candidate_C_4x18x16_plus17x16x64_bytes": 74240
  },
  "storage_design": "retain full learner snapshots at250 and500 games per cell plus emergency safe-stop snapshot; immutable per-game journals; verify exact recovery in technical gate. Do not inherit25-game full-table snapshot cadence",
  "storage_estimate_bytes": 600000000,
  "cost_estimate": "current local replay anchor ~212s for3000 games; other cells online costs unknown. Conditional envelope 900-1700 research seconds, not a measured guarantee",
  "technical_gate": "first profile 512 frozen transitions, both algorithms and representations, no evaluation seeds; verify scalar reference TD, address bounds, reward/terminal conventions, no trained weights, checkpoint exact resume",
  "start_gate": "conservative measured extrapolation all6000 training+2400 evaluation+replay+reserve <=1750s research and <=6900s whole, RSS<=1GiB artifacts<=2GiB; otherwise HOLD without reducing registered counts",
  "success": "primary shared-seed lower95%>0 with >=2/3 initialization blocks improving; report block t interval separately. Nonpositive/contradictory result or missing high-tile support => HOLD on scaling; do not infer learning limit",
  "status": "design only; no Phase7.23 implementation, training or new seeds executed"
}
```

## 費用・保護

既存テストのUTF-8/CP932不一致はUTF-8モードで全件再確認。失敗分も時間とログを保存。666テスト・ruff lint・変更書式・wheel成功。全旧資産の事前事後SHA一致。
```json
{
  "baseline": "f63d1ff7db53cf71e46c56df06e23cd7e968cc21",
  "new_training_games": 0,
  "new_evaluation_games": 0,
  "replayed_training_games": 9000,
  "replayed_evaluation_games": 2800,
  "research_seconds": 71.38570632741903,
  "phase_seconds": 3853.000269651413,
  "artifact_bytes": 60189062,
  "peak_rss_bytes": 697548800,
  "tests": 666,
  "protection": {
    "unique_files": 633047,
    "additional_files": 6685,
    "manifest_sha256": "96c54735b8708a36681659b5d6829ac37f445473297731262ee843dc08639964",
    "unchanged": true
  },
  "recorded_recovered_failures": [
    "quality-resources.json",
    "tests-resources.json"
  ],
  "push_performed": false,
  "phase723_started": false,
  "stop_after_phase": true
}
```
