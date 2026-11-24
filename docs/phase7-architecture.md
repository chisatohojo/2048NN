# Phase 7.0 — 第二世代AIの共通アーキテクチャ

2026-11-24 JST。基準 `f459cda3d69567399f20ea5fb36298972abe8e36`。
本書のコンポーネント・API・パラメータは設計案であり、Phase 7.0で学習器や新アリーナを実装していない。
[第一世代の凍結](phase6-final-summary.md)と[先行研究](phase7-research-survey.md)を前提にする。

## 研究系統と境界

| 系統 | 目的・学習表現 | 最初の研究単位 | 共通化する部分 |
| --- | --- | --- | --- |
| A 攻略性能 | 新規初期化の大きいafterstate価値。新6-tuple＋楽観的TD/TC、後にCNN価値等を比較 | 旧モデルへの追加微調整ではなく、新表現・新規seed・必要学習量を評価 | ルール、seed発行、episodeログ、checkpoint、評価、観戦 |
| B 進化・観戦 | ランダム初期化の独立した小NN個体群。世代GA | 固定構造・突然変異のみ。学習曲線・家系・実推論を再現 | 同上。個体群と表示数は別設定 |

性能と観戦の品質を別の受入条件にする。Bが既存N-Tupleを上回るとは仮定しない。
学習済みN-Tupleを教師/初期値に使う方式を行う場合は、別の実験ID・条件名に分離する。
旧99面アリーナと旧CLIは維持する。新しいコードの配置候補は
`src/learning_2048_gen2/` と `src/learning_2048_evolution_arena/`、新CLI候補は
`evolution-2048`、localhost port候補は18746。今回これらの入口は追加していない。

## データの所有権と処理の流れ

```mermaid
flowchart LR
    Config[固定計画・seed台帳] --> Trainer[独立した学習サービス]
    Trainer --> Workers[有界CPUワーカーとゲーム環境]
    Workers --> Store[追記ログ・検証付きcheckpoint]
    Store --> Eval[別seedの選抜・独立評価]
    Workers --> View[間引いた観戦snapshot]
    View --> API[ローカル読み取りAPI]
    API --> Browser[可変面数の観戦ブラウザ]
    Store --> Replay[リプレイ・世代比較]
    Replay --> Export[Playwrightで映像再構成]
    Archive[第一世代の読み取り専用モデル] --> Eval
```

学習サービスが唯一のゲーム状態・RNG・遺伝操作の所有者となる。
ブラウザは読み取りクライアントで、viewport、FPS、対象個体の変更は学習状態に作用しない。
既存CLIはブラウザの寿命にサーバを合わせているため、その親子構造を新しい学習に流用しない。
新サービスを独立起動し、ブラウザを閉じても稼働する。再接続はrun IDとevent cursorから行う。
学習停止は明示的な管理コマンドでのみ要求し、最後のcommitを完了して終了する。
外部公開・クラウド・telemetryは必要ない。bindは127.0.0.1、別runの誤操作を防ぐrun tokenを使う案とする。

学習個体数N、同時ゲーム状態数、CPU worker数、観戦選択数、表示数、描画FPSを別々に持つ。
CPU workerが2でも複数episodeを小刻みに進めて8面の生存盤面を表示できる。
同時状態を2つしか用意しない実行設定では、残りを「待機」と表示し、実プレイを偽装しない。
世代中はgenomeを不変とし、終了結果をepisode ID順に集約する世代barrierを使う。
worker完了順が次世代やPRNG消費を変えないようにする。

## ゲーム環境・方策インターフェース

原作準拠の4×4盤面、1手で各タイルは1回だけ合体、合法手のみを実行、
出現位置は空きマス一様、2/4は0.9/0.1、ゲーム得点は合体した真の点数とする。
学習目的上の値をゲーム得点へ加算しない。旧達成ボーナスやclip済みタイル表現を暗黙に引き継がない。
state（出現後）とafterstate（移動・合体後、出現前）をschemaで区別する。
第二世代の盤面は実タイルrankを保持し、NNの符号化上限と保存盤面の上限を分離する。

| 契約案 | 入出力・責任 |
| --- | --- |
| Environment.step(action, spawn_rng) | board_before、legal_mask、afterstate、merge_score、spawn、board_after、自然終了を返す |
| Policy.act(observation, policy_rng, trace_request) | 合法手上の選択。model SHA、encoder版、推論版を付記。探索はspawn_rngを消費しない |
| Genome/ValueCheckpoint | 構造・全FP32重み・型/shape・学習方式・元seed・親・SHAを保存。許可外pickleを読み込まない |
| EpisodeResult | raw score、最大タイル、到達step、操作数、終了理由、seed、policy hash、ログcommitを持つ |
| Learner.advance(committed_results) | 固定計画に従う世代生成/価値更新。観戦要求とは無関係 |
| Spectator.snapshot(cursor, filters) | 間引き済み現在像。状態を変更しない。時刻・遅延・取得欠落を表示 |

終了理由は `natural_game_over`、`step_cap`、`budget_stop`、`user_stop`、`error` を別値にする。
12,000手上限での評価は打切りであり自然終了に数えない。到達時停止評価は別protocol IDとする。
新しい高速環境を作る場合、旧環境を正解として合法マスク・4方向合体・得点・出現を
10,000盤面と記録済み完全ゲームで照合してから学習に使う。
ただし独立性能評価や診断の盤面を新方式のチューニング素材にせず、技術検証専用の新seedを使う。

## Seedの分離と評価契約

旧台帳は[凍結索引](../artifacts/phase70/freeze-index.json)と
[記録seed集合](../artifacts/phase70/legacy-seed-ledger.json)を起点とする。
旧計画のstart/count/派生streamも予約する。過去の整数と偶然一致しないだけでは未使用保証にしない。
新規発行前に、旧全範囲、新旧run manifest、候補batchの重複を検証する。
P7.0では新規学習/評価seedを発行していない。

| 新台帳の役割 | 使用・漏洩防止 |
| --- | --- |
| technical | ルール、RNG、再開、負荷の検証専用。性能評価に含めない |
| train | 世代内共通seed。世代をまたぐfresh batchで突然変異の選抜に使う |
| generation_selection | champion等の選抜専用。複数候補を同じseedで測る。反復参照するため独立評価ではない |
| independent_test | ソース・全重み・計画の固定後に初めて開く。途中結果から再選抜せず、再利用しない |
| init/mutation/tie/scheduler | ゲームの出現seedとは別PRNG stream。stateと導出versionをcheckpoint化 |

共通ゲームseedは同じ開始条件と確率列を与えるが、異なる方策の後半の盤面を同一にはしない。
公平な性能比較では同じルール・通常開始・上限・停止条件、同等の推論時間予算を明記する。
固定5第一世代モデルと複数の独立した第二世代学習runを、**新しい共通評価seed**で比較する。
独立学習runが5件未満ならその限界を明示し、世代数や同一個体のゲーム数を独立モデル数にしない。
モデル単位区間と共通seed単位区間を併記し、希少成功は実件数・対応discordant件数も報告する。
主要性能指標は通常開始8192率。2048/4096/16384/32768、得点分布、上限打切り率、
推論時間平均/P95・学習時間/step数・ピークRSSを全て併記する。
観戦の見やすさ、再接続、記録完全性は別の指標で判定する。

## 永続化・再起動

出力候補は `runs/phase7/<experiment_id>/<run_id>/`。旧runsへの書込みを許さない。
resolved pathがこの専用root配下であること、junction/symlinkで外へ出ていないことを確認する。
旧モデルはread-only adapterでhashを検証して読むだけとし、学習器へ保存先を渡さない。
旧成果物の上書き・自動prune・reset/cleanを行わない。

追記イベントの最低schema案：

```json
{
  "schema_version": 1,
  "run_id": "proposal-only",
  "sequence": 0,
  "event_type": "move",
  "generation": 0,
  "individual_id": "genome-id",
  "episode_id": "episode-id",
  "model_sha256": "full-genome-hash",
  "rules_version": "pinned-rules-hash",
  "encoder_version": "rank-onehot-v1",
  "step": 0,
  "board_before_sha256": "hash",
  "action": "up",
  "merge_score": 0,
  "spawn": {"cell": 0, "rank": 1},
  "board_after_sha256": "hash",
  "score_after": 0,
  "rng_cursor": 0
}
```

これは例示schemaであり実ゲーム記録ではない。実装では初期盤面・初期得点・全rank盤面、
実出現、ゲームRNG state/アルゴリズム、policy PRNG、操作数、終了理由も復元できるよう保存する。
genome生成・親・突然変異設定・評価batch・champion更新・世代commitは別eventとして関連付ける。
ログとcheckpointは一意な連番ファイルをexclusive作成し、data書込み→flush/fsync→
SHA/長さ付きcommit作成とする。renameで既存checkpointを置換する方式を避ける。
世代snapshotには全個体・未完了task・完了episode集合・PRNG state・累積時間/容量を含む。
再開時はcommit済みの最大整合点を採用し、完了済みepisodeは再実行しない。
孤立data・破損commit・二重起動lock・model不一致は隔離して安全停止し、推測で修復しない。

通常は最大500操作または1秒ごと、およびepisode/世代境界で永続化する候補とする。
ブラウザ切断では学習データを失わない。OS/電源断では未commit区間が失われ得るため、
再開時にその区間を明示し、commit済み結果との二重集計を防ぐ。
表示用queueは有界で古いsnapshotを捨てられるが、正本のゲーム/世代eventは捨てない。
ディスク不足では新しい学習を止め、最後の整合点を残す。

## 実際のNN情報を表示する契約

traceには `model_sha256 / board_sha256 / step / encoder_version / inference_version` を付け、
実入力、各層の実活性、出力logit、合法マスク、選択操作、同点処理を記録する。
学習の全手の活性を保存せず、観戦中個体・highlightをsamplingできる。
後から同じ重み・盤面で計算した値は「保存盤面からの再計算」、未記録は「未取得」と表示する。
再計算は方策を別の未来へ進める処理ではない。
実重みの一部だけ描画する場合は抽出規則・表示本数/全本数を示す。
突然変異GAに存在しない逆伝播lossや勾配を生成して見せない。
N-Tupleは実active feature・lookup値・和を示し、架空のNN結合図を割り当てない。

## 安全停止と将来の計算予算

P7.0の制限はCPU最大2、数値library1thread、Pythonプロセス群RSS≤1GiB、累積2時間以内、
新規成果物≤2GiB。監査scriptは2論理CPUへのaffinity、RSS 0.25秒監視、
1.9GB/6,900秒の手前停止、容量10秒監視を使用する。
上限判定はsamplingであり瞬間ピークの厳密なOS hard limitではない。
再開でstart epochを更新しない。今回は学習や新規性能rolloutを行わない。

将来は別フェーズで予算を固定してから実行する。候補は[ロードマップ](phase7-roadmap.md)に記載する。
wall time・CPU・tree RSS・全新規ファイル・ディスク空き・非有限重み・ログ整合性・
異常なstep停滞を監視し、異常時はtask発行を止めて安全なcommitを試みる。
権限・空き容量不足で保存できない場合は失敗を明示して停止し、旧成果物を削除して空間を作らない。
