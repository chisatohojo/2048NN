# Phase 7.0 — 次世代2048 AIの先行研究調査

調査日2026-11-24 JST、最終監査2026-11-25 JST。公開論文、著者資料、著者/実装者の公開ソースを参照した。
ローカルモデルやログを外部に送信せず、公開URLの検索・取得のみを行った。
以下は公表値であり、今回の再現実験ではない。未確認項目を推測で埋めない。
方式の難易度・実機適性・次期採用順位は本プロジェクトとしての設計判断である。

## 読み方と比較条件

平均得点、最大タイルがちょうどXの割合、X以上到達率、達成時停止、自然終了、操作上限は異なる。
同じ「ply」でもchance節点を含む数え方とプレイヤー手数の数え方がある。
単一best networkの評価、5回学習の平均、100ゲーム、100万ゲームも区別する。
1秒/手の探索と既存高速2手を率だけで順位付けしない。
論文公開日とコードrepositoryの作成日は別の情報として記録する。

## 価値学習・探索の主要一次資料

| ID・資料・公開日 | 原理・表現・学習量 | 公表結果・探索・資源 | 読み取りと未確認事項 |
| --- | --- | --- | --- |
| S1 [Szubert & Jaśkowski, Temporal Difference Learning of N-Tuple Networks for the Game 2048](https://mszubert.github.io/papers/Szubert_2014_CIG.pdf)、CIG 2014年8月 | Afterstateの局所タイル組をlookup tableで足し合わせ、TD誤差で更新。対称性を利用 | 貪欲1-plyで2048が97%超 | 手を動かした後・出現前の価値を学ぶ根拠。今回採用する実装に対応する厳密な学習時間・CPU仕様・コードlicenseは未確認 |
| S2 [Yehほか, Multi-Stage Temporal Difference Learning for 2048-like Games](https://arxiv.org/abs/1606.07374)、arXiv 2016-06-23 | 到達段階別N-Tuple。3段階に各500万episode、比較総量1,500万episode | 3-plyで32768 18.31%、追加調整版31.75%、10,000ゲーム中65536が1回 | abstractの初期版と調整版は別条件。CPU/RAM/経過時間の完全な対応は未確認。2017年誌掲載、[DOI](https://doi.org/10.1109/TCIAIG.2016.2593710) |
| S3 [Jaśkowski, Mastering 2048…](https://arxiv.org/abs/1604.05085)、初版2016-04-18、改訂2016-12-12 | TC、遅延更新、16段階のweight promotion、冗長特徴、carousel shaping。4×10^10行動の学習 | 最良構成の学習5.47日。1000ms/手で平均609,104・32768 70%（100ゲーム）。評価i7-4770K 3.5GHz単一thread | 5×6-tuple等、最良16段階は約13.422億重み。表IV/Vの条件。探索時間・大量学習込みであり、既存2手の置換根拠にはしない |
| S4 [Guei, Chen & Wu, Optimistic TD Learning for 2048](https://arxiv.org/abs/2111.11090)、arXiv 2021-11-22、[誌掲載2022-09-01](https://scholar.nycu.edu.tw/en/publications/optimistic-temporal-difference-learning-for-2048/) | 高い初期価値で未訪問を探索するOTD/OTC、TCで更新幅を適応。共通実験100M episode/network、5回、Xeon E5・20thread | 4×6 OTCの1-plyは平均280,123、8192 93.00%、16384 67.79%、32768 5.32%。1M試験×5学習 | 同表の3/5-plyとは試験件数が違う。2段階8×6＋tile-downgradingのbest 6-plyは平均625,377・32768 72%、100ゲーム。65536 0.02%は別の3-ply 10,000ゲーム条件。最終構成の段階別総学習量の完全照合は未確認 |
| S5 [Matsuzaki, Developing Value Networks…](https://www.jstage.jst.go.jp/article/ipsjjip/29/0/29_336/_pdf)、JIP 29、2021年4月、[DOI](https://doi.org/10.2197/ipsjjip.29.336) | CNN価値関数を強化学習。大きなbatch、対称性、構造、ゲーム固有処理を検討 | 最良設定240時間学習。平均228,100（1-ply）、406,927（3-ply Expectimax） | 「深層RLは2048に不向き」と断定できない一次例。今回確認範囲では正確なGPU機種・episode総量・対応する到達率・補助コードlicenseは未確認 |
| S6 [Guei, On Reinforcement Learning for the Game of 2048](https://arxiv.org/abs/2212.11087)、arXiv 2022-12-21、本文表紙2023-01-10 | 博士論文。N-Tuple＋MCTS、CNN、Gumbel/Stochastic MuZeroの結合を検討 | §4.4.3は3 block×256 filter SE-ResNet、学習3 simulation/手の例、試験50 simulation/手・100ゲーム、平均394,645 | episode数・全学習資源・独立到達率は未確認。単純GAや単純DQNの成績ではない。§4.3のMCTSには学習価値を使う |
| S7 [Antonoglouほか, Planning in Stochastic Environments with a Learned Model](https://openreview.net/pdf/f49fc80947707469997960f573102cea38cafb0f.pdf)、ICLR 2022、[著者解説2022-05-15](https://www.julian.ac/blog/2022/05/15/planning-in-stochastic-environments-with-a-learned-model/) | Stochastic MuZero。決定論的afterstateと確率的chance遷移を分離して学習・MCTS | 著者が2048実験を掲載。本調査では図から数値を読み取らず、厳密な率・学習量・全資源は未確認 | 学習済み遷移モデルまで必要で実装難度が高い。Phase 7.1には重い |
| S8 [Rodgers & Levine, An Investigation into 2048 AI Strategies](https://phil.rodgers.ai/papers/2048_CIG2014.pdf)、CIG 2014 | MCTSのrolloutと深さ制限探索・ヒューリスティックを検討 | 歴史的な2048 MCTS一次資料。今回の再取得にtimeoutあり、特定の率・rollout予算・CPU・licenseは未確認 | MCTS一般の優劣をこの小規模比較だけで決めず、S6の価値付きMCTSと区別する |

S4の単段階4×6は、複雑な深い探索だけでなく、価値表現・初期化・更新則にも大きな余地があることを示す。
一方、既存17×4-tupleの重みへの小補正がその成績へ結び付くという証拠ではない。
系統Aは新規初期化・新しい表現と学習量を設計対象にする。

### 撤回・未検証の情報

Prady Saligram、Tanvir Bhathal、Robby Manihaniによる
[2048: Reinforcement Learning in a Delayed Reward Environment](https://arxiv.org/abs/2507.05465)は
arXiv:2507.05465、2025-07-07初版、2025-07-24のv2で撤回済み。
[arXiv v2の著者による撤回通知・Comments欄](https://arxiv.org/abs/2507.05465v2)を
2026-11-25 JSTに再確認した。評価ログの欠落・重複による集計誤りが理由として記載されている。
初版/授業資料のDQN・PPO・QR-DQN・H-DQNの数値を有効な性能根拠には採用しない。
検索結果に残る最大得点を、そのまま「確認済み到達性能」として使わない。
今回見つかった2048のGA/NEAT例についても、独立seed・複数学習run付きの高8192率は確認できていない。

## 公開コードとlicense

取得日のrepository情報、default branch、完全commit SHA、作成日・commit日・API license判定を
[公開repository台帳](../artifacts/phase70/public-repositories.json)に固定した。
下表の日付は特記しない限りrepository作成日で、性能表の初回公表日とは限らない。
依存コードや配布重みの権利は各コードのlicenseだけでは確定しない。今回はコードを取り込んでいない。

| 実装・作成日 | 確認できた内容 | license・採用上の注意 |
| --- | --- | --- |
| [moporgic/TDL2048](https://github.com/moporgic/TDL2048)、2021-04-08 | S4著者のCPU向けTDL2048+。N-Tuple・TD/TC・複数構成の比較先 | READMEのMIT表記。取得HEADは論文当時の実験版と同一と保証しない |
| [ziap/2048-tdl](https://github.com/ziap/2048-tdl)、2021-03-08 | i5-8300H、4×6重み256MB/8×6 512MB。1-ply 100,000ゲーム平均201,381、8192 73.86%。3-ply 1,000ゲーム平均419,479、8192 95.5% | MIT。READMEの3-plyを内部でdepth2と呼び、深さの名前を単純移植できない。TC用配列は重み以外に必要 |
| [nneonneo/2048-ai](https://github.com/nneonneo/2048-ai)、2014-03-19 | bitboardの高速Expectimaxと手作り評価。学習episodeを要しない探索系統 | MIT。探索・確率枝刈り等のコストを明示して比較する。今回の実機速度・統一条件の率は未測定 |
| [macroxue/2048-ai](https://github.com/macroxue/2048-ai)、2019-01-11 | lookup table＋探索。READMEの2019年表depth8、1,000ゲーム、平均647,347、8192 99.5%、32768 72.1%、65536 2.8%。Xeon 2.3GHz、15手/秒 | GPL-3.0。後の大きい表の成績と混ぜない。表生成の総資源・全データ容量は未確認 |
| [game-difficulty/2048EndgameTablebase](https://github.com/game-difficulty/2048EndgameTablebase)、2024-05-12 | endgame DP表を併用。README現行表はundoなし1,200ゲーム、適応depth1–9、平均772,353、32768 86.1%、65536 8.4% | GPL-3.0。著者による公開実装の自己報告、独立再現ではない。全tablebaseの容量・生成費用・表の公開日は未確認。一形成の小容量を全体容量にしない |
| [TJWei/2048-NN](https://github.com/tjwei/2048-NN)、2016-06-17 | Theano/Lasagne NN。代表pretrainedは高度な既存AIを教師とした教師あり学習。100,000試験平均85,351.8 | MIT。max tileちょうど8192が34.500%、16384が0.177%なので8192以上は34.677%。純粋RL/ランダム初期進化の成果とは扱わない |
| [soh09/2048_NEAT](https://github.com/soh09/2048_NEAT)、2023-11-23 | READMEの開始日は2023-11-22、WIP。NN・世代・ログの実装例 | MIT。統一条件の高タイル到達率・学習量・資源は未確認。強さの根拠には採用しない |

## 進化型AIの原理と候補比較

[Stanley & Miikkulainen, NEAT](https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf)
（Evolutionary Computation 10(2)、2002年）は、構造・重みを進化させ、innovation IDで交配を整列し、
種分化で新構造を保護する。論文のpole balancingの成績を2048の成績と置き換えない。
[neat-python](https://github.com/CodeReclaimers/neat-python)はBSD-3-Clauseで、今回導入していない。

[Salimansほか, Evolution Strategies…](https://arxiv.org/abs/1703.03864)
（2017-03-10、改訂2017-09-07）は、パラメータ摂動と報酬から分布の改善方向を推定する。
大規模CPU並列のAtari/MuJoCo実験であり、2048の到達率は報告対象ではない。
[公式starter](https://github.com/openai/evolution-strategies-starter)はMIT、現在archived。
古いクラウド用依存を今回導入しない。

[Suchほか, Deep Neuroevolution…](https://arxiv.org/abs/1712.06567)
（2017-12-18、改訂2018-04-20）は固定構造NNの重みを選抜・突然変異するdeep GA。
Atari等の結果と4M超パラメータは2048での実証ではない。
[著者コードlicense](https://github.com/uber-research/deep-neuroevolution/blob/master/LICENSE)は
Uberと含まれるOpenAI部分のMIT型条項を確認したが、GitHub APIはNOASSERTIONと返した。
API表示だけで一括MITと判定せず、将来取り込むファイルと第三者条件を再照合する。

| 方式 | 仕組み・表現 | 実装難度 / 観戦との相性 | 学習量・資源と本PCでの位置付け |
| --- | --- | --- | --- |
| 固定MLP＋重み突然変異GA | 各個体が同形NN。評価後に親選択・摂動、エリート保存 | 低〜中 / 家系・実重み・世代が明瞭 | 小規模CPUから開始可。2048で必要な世代数・到達率は未確認。7.1推奨 |
| GA＋交配 | 複数親から重みを混合 | 中 / 親子は見やすいが隠れunitの並べ替えで単純交配が壊れ得る | 交配の効果を測る追加実験が必要。初回は導入しない |
| ES | 摂動集団から中心パラメータを更新、順位変換・対称摂動等 | 中 / 集団は摂動試行で、個体の家系という説明とずれる | 多数rolloutの費用、ノイズとbatch数を実測してから候補にする |
| NEAT・構造進化 | 接続/ノード追加、innovation整列、種分化 | 高 / 構造の成長は魅力的 | 可変構造の推論・checkpoint・可視化・再現性が増える。7.1後の候補 |
| OTD/OTC＋新6-tuple | afterstate lookup、楽観初期化・TC、対称性、必要なら段階化 | 中〜高 / 実特徴値や段階の可視化が適切 | CPU実績が強く系統A優先候補。表とTC統計がRAMを消費 |
| CNN afterstate TD | one-hot盤面をCNN価値へ、実合体報酬＋TD | 高 / 活性・価値分布を可視化可能 | GPU候補。S5の240時間を現在PCの時間へ換算できない |
| Expectimax | 行動max、出現を既知確率で期待値化、末端価値 | 中 / 判断木を部分表示可能 | 探索深さ・枝数で費用急増。基準は既存高速2手を固定 |
| MCTS＋学習価値 | chanceを確率標本化、価値で葉を評価し訪問配分 | 高 / 訪問数・分布は見える | rollout/推論予算を固定した公平比較が必要。現在の強さは未実測 |
| Stochastic/Gumbel MuZero | 価値・方策・確率遷移を同時学習し探索 | 非常に高 / 実モデルと探索を可視化可能 | ソフトウェア・GPU・多数実験の予算が必要。初期実装にしない |
| DP endgame table | 限定形成の状態を後ろ向きに解き探索と併用 | 高 / 解ける形成の説明は可能 | 強い公開例あり。ただし全表作成費用未確認、保存容量とlicenseの再調査が必要 |

## 本PCへの含意と推奨

実機はi9-12900K、RAM約15.65GiB、RTX 4060 VRAM8,188MiBだが、
調査時の空きRAMは約4.73GiB。現venvのPyTorch 2.9.0はCPU版でCUDA利用不可。
GPUを学習に使うには別環境・明示した導入/計算予算が必要。

単段階4×6、radix16のFP32重みは4×16^6×4 byte = 256MiB。
TCの符号付き/絶対TD累積を各FP32で持てば計768MiBで、プロセス・作業領域も必要になる。
2段階8×6は重みだけで1GiB、同じTC統計込みで約3GiB。
16段階最良モデルの約13.422億重みは約5GiB（重みだけ）で、現状の空きRAMと旧1GiB上限を超える。
S4の100M episode・20threadを現在の2thread・2時間のまま再現できるとは判断しない。
演算速度や到達率は今回測定していない。

**Phase 7.1の最初の学習方式は「ランダム初期化した固定小MLPの突然変異のみの世代GA」1つを推奨する。**
系統Bの成長観戦と共通記録基盤を小さく検証できるためで、攻略性能の最有力という意味ではない。
系統Aの攻略研究には、新しい6-tuple価値表現での楽観的TD/TCを優先候補とする。
両者を同時に実装・チューニングせず、[ロードマップ](phase7-roadmap.md)で段階を分ける。
目標の8192 50%以上等は研究目標で、今回の実証性能ではない。
