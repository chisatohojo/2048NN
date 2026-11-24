# Phase 7.0 — 研究方針・計算予算・次期ロードマップ

2026-11-24 JST。第一世代の凍結基準は `f459cda3d69567399f20ea5fb36298972abe8e36`。
P7.0の成果は[第一世代総括](phase6-final-summary.md)、[一次資料調査](phase7-research-survey.md)、
[共通基盤](phase7-architecture.md)、[進化アリーナ](phase7-evolution-arena-design.md)と本書。
新しい学習・性能rollout・正式モデル採用・既存UI置換は行っていない。
2026-11-25 JSTに利用制限から再開し、既存の変更・検証結果を保持して最終監査を完了する。
累積予算の開始時刻は元のままで、完了済みpytest・wheel・全件hash照合を再実行しない。

## 推奨する最初の実装

**Phase 7.1は、ランダム初期化した固定小MLPを突然変異のみで進化させる世代GAを1方式だけ実装する。**
目的は学習→個体選抜→親子記録→次世代→再開→実データ観戦を一貫して検証すること。
既存N-Tupleの微調整・教師利用を行わない。GAが最強方式という研究結果ではない。
攻略系統Aには、文献上の根拠が比較的強い新6-tupleの楽観的TD/TCを別の次段階で設計する。
Phase 7.1にGA・ES・NEAT・CNNを同時実装して選び直す計画にしない。

| 段階 | 実装・実験単位 | 進むための条件 |
| --- | --- | --- |
| 7.1 | 固定MLP突然変異GA、seed役割分離、独立学習サービス、追記checkpoint、最小1/4/8面観戦 | ルール照合、合法手、同点、表示非干渉、再接続、再開一致、親子hashが成立。初期ランダム固定個体群を対照に別選抜seedで成長を記録 |
| 7.2 | 保存世代の再生、世代比較、実NN重み/活性、家系、16/32面の可読性、WebM出力 | 保存eventから盤面・得点・操作・終了理由が一致。表示が実データに結び付き、録画停止で学習が止まらない |
| 7.3 系統A | 新規初期化の新tuple価値、CPU学習engine、楽観初期化/TCを順に比較 | メモリpilot・速度計測後の予算固定。素の新表現を対照に更新則を分離。旧モデルのfine-tuneではない |
| 後続A | 段階学習、weight promotion、高タイル表現、探索予算の比較 | stageや探索変更は別条件。現在の5固定モデルに対して新しい独立seedで比較 |
| 後続B | GAへの交配、ES、またはNEATの1方式を選ぶ追加研究 | 7.1の限界を診断し、改善仮説・計算費用・実装licenseを事前登録 |
| 長期候補 | CNN afterstate TD、学習価値付きMCTS、Stochastic/Gumbel MuZero、endgame表 | 新たなGPU/CPU/RAM/容量予算と実装正当性。複雑さを理由に無条件採用しない |

7.1の実装範囲は、GAと最低限の観戦・記録・評価契約に絞る。
世代最高得点だけを根拠に改善を宣言しない。train、generation-selection、independent-testを画面でも分ける。
表示面数を1→8→32へ変更しても、同一seed/genomeの操作・得点・次世代hashが変わらないことを検証する。
browser切断、途中停止、checkpoint直後/直前の再開、完了episodeの重複防止、破損保存拒否をゲートにする。

## 実機確認と実現可能な規模

[実機記録](../artifacts/phase70/hardware.json)はread-only問い合わせで取得した。
速度benchmark・GPU負荷試験・新学習は行っていない。

| 項目 | 実測/確認 | 設計への含意 |
| --- | --- | --- |
| CPU | Intel Core i9-12900K、16 physical/24 logical | 現行2thread制限のまま開始可能。全core使用や長時間実行を承認済みと解釈しない |
| RAM | 16,800,235,520 byte、約15.65GiB。調査時空き5,078,081,536 byte、約4.73GiB | OS/他アプリが使用中。物理16GB全部を学習へ割当てない |
| GPU | nvidia-smi: RTX 4060、VRAM 8,188MiB、driver 610.88 | ハードウェア候補。実効学習速度・CUDA版動作は未確認 |
| 現在のPython | PyTorch 2.9.0+cpu、CUDA buildなし、cuda.is_available=false | 現venvでGPU学習できるとはしない。将来別venvで導入・再現性を固定 |
| ディスク | 調査時空き27,891,367,936 byte、約25.98GiB | 数百GBの表・無期限全画面録画は現状計画に含めない |
| 観戦 | Playwright 1.56.0、Chromium 141.0.7390.37、主画面1920×1080 | 8面案の寸法/文字幅を確認。完成UIの視認性QAは未実施 |
| 映像 | MediaRecorderのWebM/VP8形式宣言true、同梱FFmpegのVP8/PNG encoderあり | 再生対応・実WebM生成/書出しは未検証。MP4/H.264は将来の追加ソフト・license・予算を後で固定 |

GA案20,708 parameterの全genomeは64体で約5.06MiB、256体で約20.22MiB。
したがって32〜64体の技術pilotはメモリ面で現実的な開始候補であり、128〜256体も
重み本体だけなら小さい。ただしepisodeの長さ、Python overhead、ログ、世代評価時間は未計測で、
2時間で何世代成長するかは確約しない。N=64ならtrain512ゲーム/世代、
champion選抜は最大5候補×32=160ゲームが追加される。

初期の技術計測で実ゲームstep/sを `q`、平均episode長を `L`、世代数を `G` とすれば、
予定時間は概ね `G*(N*8+selection_games)*L/q + checkpoint/IO時間`。
既存高速2手の時間から新しいNN/GAの学習時間を推定しない。
強くなってLが伸びれば計画時間も伸びるため、累積予算で停止し未完了世代を選抜しない。

系統Aの4×6、radix16の重み256MiB＋TC2配列512MiBは、1GiBに余裕が少ない。
最初のengine照合は2×5/4×5等の小さい新規表でもよいが、論文の4×6性能と同等とは扱わない。
2段階8×6の重み＋同形式TC統計は約3GiBで、空き4.73GiBでは他領域も考慮した再点検が必要。
100M episode・20thread、5日前後の学習という文献条件を現在の安全予算へ縮められる証拠はない。
実際の推論/学習速度を測る前に、大規模基礎学習の終了時刻や性能を約束しない。

## 将来の計算予算案 — 実行許可ではない

P7.0の2時間・2thread・1GiB・2GiB上限を変更しない。
次Phaseでsource/model/seed・主指標・資源・停止/再開条件をローカルコミットしてから実行する。
長時間学習は別フェーズで明示的に予算を固定する。

| 予算案 | CPU・RAM | 時間・保存・運用 |
| --- | --- | --- |
| 7.1技術pilot | 2論理CPU affinity、各数値library1thread、Python tree RSS≤1GiB | 最大60分候補、32体から技術確認、成果物≤2GiB。速度確認後に次の規模を固定 |
| 7.1開発計画 | 原則同じ2CPU/1GiBから。N=64は世代時間測定後に固定 | 最大2時間以内の別計画。止めた時計を再開でリセットしない。自動追加世代なし |
| 将来の8時間学習 | 4論理CPU候補、worker各1thread、train RSS≤2GiB、UI別枠≤512MiB | 事前空きRAMと実RSSを確認、system空きRAM床2GiB、成果物≤6GiB、ディスク空き床15GiB |
| 将来の24時間以上 | 8時間の実測を再評価後に別途提案 | 期間・熱/停滞監視・容量・再開を固定。7.0や8時間計画の承認から自動延長しない |
| 将来のGPU | 別CUDA環境、VRAM上限案6GiB、CPU/RAMも別途指定 | 互換性と実速度を最初に確認。今回driver/依存を変更しない |

checkpointは遅くとも30分ごとの全世代snapshotに加え、episode/世代境界と短いmove chunkで保存する。
時間・容量はmanifestの累積値を再開時に引き継ぎ、2重起動lockを検証する。
異常値、RSS/容量/空き容量超過、書込み異常、長時間進捗なしでは新taskを停止する。
世代の全重みは64体×500世代で約2.65GB（decimal、ログ除外）になる。
ログ・snapshot・映像も同じquotaに含め、記録可能な世代数を予定時点で計算する。
quotaに達したら停止する。旧成果物や保存済み祖先を自動削除して続行しない。

## 攻略目標と判断基準

長期目標は通常開始で2048≥99%、4096≥90%、8192≥50%、16384≥10%、32768到達。
現時点で達成可能性が確認された数字ではない。公表強者の存在は目標の参考だが、
本PC・本予算・新方式での到達保証にはならない。

| 段階 | 性能上の研究目標 | 判定の扱い |
| --- | --- | --- |
| B初期 | 再現可能なランダム初期化から、固定初期個体群より選抜用seedで成績が成長する | 観戦・進化基盤の成立。既存攻略AIを超えなくても別軸で価値がある |
| A基礎 | 新表現の学習効果を未学習/更新なし対照で示す | 予算と表現が小さいpilotの成績を最終方式の限界にしない |
| A比較 | 既存約48%4096・約1%8192を上回る候補を開発評価で得る | 同じ上限・新共通seed、推論費用込み。広い区間ならHOLD |
| 高タイル | 8192を10%→25%→50%、16384を1%→10%へ段階的に目指す | 途中値も暫定目標。新規独立評価と必要標本数を各段階で検討 |
| 長期 | 2048 99%、4096 90%、32768も安定到達を目指す | 攻略性能、学習資源、観戦品質を別々に報告 |

学習の独立runを基本5件とし、共通ゲームseedで対応比較する。
モデル差の区間とゲームseed差の区間、成功実数、P95推論時間、打切り数を報告する。
独立評価を見て学習方式・N・突然変異率を調整しない。
主要性能指標が改善していなければ、空きマス・寿命・観戦の面白さだけで攻略改善と主張しない。
必要標本数・予算が合わなければHOLDとし、大量評価を自動追加しない。

## Phase 7.0の実施記録と確認

P7.0で追加したPythonは資産hash、seed台帳、凍結索引、資源監視、blank page機能確認だけ。
ゲーム本体・既存学習器・探索・UI・依存設定を変更していない。
公開情報は公開GETで参照し、モデル・ログ・private codeを送信していない。
新ゲーム生成/本学習/新モデル採用/MP4変換/依存追加/GitHub pushは行っていない。

| 確認項目 | 結果・証拠 |
| --- | --- |
| 基準 | HEAD f459cda3d69567399f20ea5fb36298972abe8e36、開始時clean |
| 全pytest | 573 passed、54ファイル別process、skip0、欠落0、重複0。[node照合](../artifacts/phase70/full-tests.json) |
| 追加テスト | 新規pytest 0件。変更は文書・監査scriptで、実装動作の変更なし。文書link・seed台帳・証拠の整合性は完了監査で検証 |
| pytest資源 | 最大process tree RSS 696,131,584 byte（約663.9MiB）、309.30秒。[資源](../artifacts/phase70/pytest-resources.json) |
| ruff | 全repo成功。[資源/終了code](../artifacts/phase70/ruff-resources.json)、全文logは `runs/phase70/ruff.txt` |
| wheel | offline build成功。`runs/phase70/final-wheel/` へ専用出力。[資源/終了code](../artifacts/phase70/wheel-resources.json) |
| 過去資産 | 130,902件、5,141,294,143 byte。前Phaseの111,544件も一致。[before](../artifacts/phase70/historical-before.json) / [after](../artifacts/phase70/historical-after.json) |
| モデル/入口 | 5固定model hash、元報告42件、設定/seed計画を[凍結索引](../artifacts/phase70/freeze-index.json)に保存 |
| seed台帳 | 6,637出典・キー別集合、抽出エラー0。不明情報を補完せず。[台帳](../artifacts/phase70/legacy-seed-ledger.json) |
| 公開コード | 10 repositoryのSHA・日付・licenseを[記録](../artifacts/phase70/public-repositories.json) |
| README | 第一世代の既存説明・操作/検証コマンドを確認。凍結対象なので変更せず保持し、再評価コマンドも実行しない。Phase 7の入口は本5文書 |

最終的な成果物容量・累積時間・wheel hash・文書link/書込み範囲確認は
[完了監査](../artifacts/phase70/completion-audit.json)に記録する。
監査jobは2CPU affinity/数値1threadで実行し、各jobのprocess tree RSSを0.25秒間隔で監視した。
記録されたピークはsampling値であり、OSの瞬間ピークを厳密に保証するhard limitではない。
本フェーズのローカルcommit IDは最終応答と、ignoredの `runs/phase70/post-commit.json` に保存する。
文書自身のcommit IDを文書内へ埋め直す循環は作らない。
Phase 7.0の完了をもって停止し、Phase 7.1は別途指示を受けてから開始する。
