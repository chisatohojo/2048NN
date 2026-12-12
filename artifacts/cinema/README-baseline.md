# 2048攻略学習AI — Phase 0〜4

Windows 11 / Python 3.12 / CPU向けの研究基盤です。原作2048に対応するゲーム環境、
一様ランダムエージェント、固定シード評価に加え、Phase 1でDQNの学習・保存・再開・推論を
実装しました。Phase 1.1では停滞診断と、合法操作を一貫して選択・学習する独立DQNを追加しました。
Phase 1.4ではAfterstate TD(0)とN-Tuple Networkによる独立した学習・比較実験を追加しました。
Phase 2では保存モデルで実際のChromiumを操作するローカル観戦画面を追加しました。
Phase 3Aでは同じAfterstate TDモデルを50kから100kへ延長し、学習量だけを変える比較を追加しました。
Phase 3Bでは独立した新5シードを追加し、旧5シードと統合した10シードで同じ比較を再検証します。
Phase 3Cでは学習量50kを固定し、有限履歴Afterstate TD(λ)と既存TD(0)を10シードで比較します。
Phase 3DではTD(0)を固定し、初回2048ボーナス4096の効果を新しい検証500ゲームで比較します。
Phase 3Eでは追加学習を行わず、学習条件と推論ボーナスを2×2で切り替えて寄与を分けます。
Phase 3Fでは固定教師が生成する同一経験を2学習器へ渡し、TD更新報酬だけを変えて比較します。
Phase 3Gでは教師B1の選択確率を0・0.5・1に固定して、報酬更新効果の経験分布への依存を検証します。
Phase 4では事前登録した3条件を、独立した最終ゲームseedで一度だけ評価します。
攻略パターンはハードコードしていません。

## セットアップ（PowerShell）

前提: Git、pipが使用できる既存Python（ブートストラップ用）、Node.js（原作比較テスト用）。
検証時のNode.jsは **24.21.0** です。実行用Pythonはプロジェクト内に別途用意します。

```powershell
cd C:\Users\megum\Documents\__SoftDev\2048-Learning-AI
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1
.\.venv\Scripts\python.exe --version
```

スクリプトはuv **0.9.7**を`.tools/bootstrap`に、CPython **3.12.12**を`.tools/python`に
インストールし、`.venv`に`uv.lock`の固定依存を同期します。
システムPythonのパッケージ、PATH、レジストリ、他プロジェクトは変更しません。
`ExecutionPolicy Bypass`はこの子プロセスにだけ適用され、設定を永続変更しません。
初回はPyPIとGitHubからのダウンロードにネットワーク接続が必要です。

既存Pythonを明示する場合:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1 -BootstrapPython 'C:\path\to\python.exe'
```

venvの有効化は不要です。VSCodeでは`.vscode/settings.json`の専用インタープリターを使用します。
フォルダーを移動した場合はvenvを再作成してください。

## 検証とベースラインの再現

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe .\scripts\verify_baseline.py
```

Phase 0の検証結果は **47 passed**、ruff check / formatとも成功。
Node.jsがない場合、原作比較はスキップせず失敗します。テストと通常実行はオフラインで動作します。
`verify_baseline.py`は100ゲームを再評価し、各ゲームの得点・最大タイル・終了状態・
操作回数・無効操作回数と集計値、Python/主要ライブラリ版、ソースハッシュの一致を検証します。
実行時間とOS表記は比較から除きます。

新しい評価結果を保存する場合:

```powershell
.\.venv\Scripts\python.exe -m learning_2048.evaluation --games 100 --seed-start 0 --agent-seed-offset 1000000 --max-steps 100000 --output runs/random-100.json
```

同名の結果ファイルが存在する場合は上書きしません。再実行時は別の出力名を指定してください。
通常のログはGit対象外の`runs/`に保存し、小さな基準結果だけを
[`artifacts/baselines/phase0-random-100.json`](artifacts/baselines/phase0-random-100.json)に保存しています。

| 指標 | 固定100ゲームの結果 |
| --- | ---: |
| 平均得点 | 1180.92 |
| 最高得点 | 2996 |
| 最大タイル（全ゲーム中） | 256 |
| 各ゲームの最大タイルの平均 | 115.84 |
| 2048達成率 | 0 / 100（0%） |
| 打ち切りゲーム数 | 0 |
| 操作回数（無効操作を含む） | 14,651 |
| 評価ループ実行時間 | 0.132544秒 |
| 操作数 / 秒 | 約110,537 |

環境シードは`0..99`、各エージェントのシードは`1000000 + 環境シード`。
4方向を常に同確率で選び、無効操作の除外や盤面評価は行いません。
1ゲーム10万操作で`TimeLimit`により打ち切り、打ち切り件数を別途記録します。
時間は環境・エージェント生成から最終ゲームの終了までの壁時計時間で、
Python起動・モジュール読み込み・JSON保存は含みません。測定機はCore i9-12900K / Windows 11、
1プロセス・CPU実行です。行合体キャッシュは最大65,536件でゲーム間共有されます。
速度はマシン負荷やキャッシュ状態で変わり、得点などの再現対象とは分けて扱います。
この100ゲームは動作確認用の基準で、攻略性能の推定や達成率の統計的保証ではありません。

## 環境APIとゲームルール

```python
import gymnasium as gym
import learning_2048  # Learning2048-v0を登録

env = gym.make("Learning2048-v0", render_mode="ansi")
observation, info = env.reset(seed=42)
observation, reward, terminated, truncated, info = env.step(3)  # 左
print(env.render())
env.close()
```

[`Gymnasium Env API`](https://gymnasium.farama.org/api/env/)に準拠します。

| 項目 | 定義 |
| --- | --- |
| 行動 | `Discrete(4)`、`0=上 / 1=右 / 2=下 / 3=左`（原作と同じ） |
| 観測 | `Box(0, int64最大値, shape=(16,), dtype=int64)`、左上から行優先、空き=0、タイルは実際の値 |
| 初期状態 | 得点0、空きマスに2枚を生成 |
| 合体 | 移動先の端から同値を合体、同じ操作で生成したタイルは再合体しない |
| 報酬 | その操作で合体したタイル値の合計。追加ボーナス・ペナルティなし |
| 無効操作 | 盤面・得点・乱数状態は不変、報酬0、新規生成なし |
| 新規タイル | 有効操作後に1枚、2を90%、4を10%、空き位置は一様 |
| `terminated` | 移動・合体不能、または2048を生成したとき（既定） |
| `truncated` | 素の環境は常にFalse、外部の`TimeLimit`で操作上限を扱う |
| `info` | `score`, `max_tile`, `won`, `moved`, `game_over` |

`terminate_on_win=False`で原作の「Keep playing」に相当する続行が可能です。
`won`は2048を生成した後にTrueを保持し、続行時の終了条件は移動・合体不能です。
盤面配列は毎回コピーされるため、エージェントが観測を変更しても環境内部は変わりません。
初回と終了後の`step()`は`ResetNeeded`、行動範囲外は`ValueError`になります。
`reset()`は`seed`のみで初期盤面を作り、任意盤面などの`options`は提供しません。
環境とランダムエージェントは独立したNumPy乱数生成器を使用します。
外部コードで`action_space.sample()`を使う場合、その乱数は`action_space.seed()`で別途固定します。

## 原作の固定と互換性

参照元は[Gabriele Cirulliの2048](https://github.com/gabrielecirulli/2048)、
固定版は[`478b6ec346e3787f589e4af751378d06ded4cbbc`](https://github.com/gabrielecirulli/2048/tree/478b6ec346e3787f589e4af751378d06ded4cbbc)です。
MITライセンスの全文と`Copyright (c) 2014 Gabriele Cirulli`を
[`third_party/2048/LICENSE.txt`](third_party/2048/LICENSE.txt)に保持しています。
再配布時もこの表示・許諾文を保持してください。
取得ファイルとGit blob IDは[`manifest.json`](third_party/2048/manifest.json)、
派生部分・利用範囲は[`NOTICE.md`](third_party/2048/NOTICE.md)に記録しました。

原作の未変更JavaScriptをNode.jsで実行し、以下をpytestで比較しています。

- 5種類のタイル値による全625行パターンと固定乱数1,000盤面を4方向に操作: **6,500ケース**
- 同じ乱数列を与えた生成・得点・勝利・終了判定: 続行モードを含む**3,968ケース**
- 初期タイル2枚の生成: **3ケース**
- 初期配置から終了まで**10ゲームの全手順**
- 原作ファイルの正確なバイト列をGit blob SHA-1と照合

タイル値を抽選してから位置を抽選する順序、空きマスの列優先列挙も原作に合わせています。
原作の`Math.random()`とNumPyは別の乱数方式なので、**同じ整数シードだけでブラウザと
同じ盤面列にはなりません**。比較テストでは両者に同一の一様乱数列を注入しています。
有限ケースの比較であり、全到達状態の形式的証明ではありません。

意図した差分はGymnasiumの観測・戻り値・例外、シード制御、外部操作上限、
ANSI表示です。ブラウザUI、アニメーション、最高得点保存、再開ストレージは対象外です。
原作は終了後の操作を無視しますが、本環境は明示的な`reset()`を要求します。
既定の勝利終了ルールとゲームの得点・生成確率は変更していません。

## 構成と次フェーズ

```text
src/learning_2048/
  rules.py          純粋な移動・合体・終了判定、有限サイズの行キャッシュ
  env.py            Gymnasium API、盤面状態、乱数・生成
  agents.py         Agentプロトコルと一様ランダムエージェント
  evaluation.py     固定シード評価、操作上限、JSON記録
  training/         DQN学習・観測変換・報酬・検証・チェックポイント・CLI
tests/              ルール・API・乱数・評価・原作比較
scripts/            専用環境の準備、ベースライン再現
third_party/2048/   固定した原作コード・ライセンス・由来
artifacts/baselines/ 小さな固定評価結果
docs/phase0-report.md 実施報告と変更ファイル一覧
```

Phase 1の短期実験ではランダム方策を上回りませんでした。次は検証シードだけで
無効操作への対処や学習設定を調べ、複数学習シードで評価する必要があります。
今回使用した最終評価セットを見ながら調整せず、以後の比較には新たな保留評価セットを用意します。
ブラウザ操作・他ゲームへの対応は後続フェーズとします。

`.venv/`、`.tools/`、キャッシュ、`models/`、`checkpoints/`、`logs/`、`runs/`、`data/`、
代表的なモデルファイルは`.gitignore`で除外します。
Phase 0はローカルGitコミットまでが対象です。リモートは設定せず、pushは別途承認後に行います。

## Phase 1: CPU DQN

基準コミットは`071ca15`です。ゲーム本体・原作比較用ソース・Phase 0の基準JSONは未変更です。
Stable-Baselines3 **2.7.0**とPyTorch **2.9.0+cpu**を固定し、Python **3.12.12**、
Gymnasium **1.2.2**、NumPy **2.3.4**を維持しています。
[SB3の前提条件](https://stable-baselines3.readthedocs.io/en/v2.7.0/guide/install.html)と
[DQN仕様](https://stable-baselines3.readthedocs.io/en/v2.7.0/modules/dqn.html)を確認し、
[PyTorch公式CPU index](https://pytorch.org/get-started/previous-versions/)からCPU版だけを取得します。
通常のセットアップスクリプトを再実行すると`uv.lock`のPhase 1依存が同期されます。

学習用の設定ファイルは省略フィールドに`TrainConfig`の既定値を適用し、
実行時に全フィールドを`runs/<実験>/config.json`へ展開して保存します。
CPUのみ、単一環境、PyTorch計算2スレッド・interop 1スレッド、MLP 128×128、
リプレイ20,000件、バッチ64、4操作ごとに1更新、学習開始1,000操作が既定です。
大量の環境並列化やGPUは使いません。設定は最大4計算スレッド・リプレイ100,000件に制限しています。

```powershell
# 5,000ステップの独立したスモークテスト
.\.venv\Scripts\python.exe -m learning_2048.training.cli train --config configs/dqn-smoke.json --output runs/phase1-smoke

# 20,000ステップの予定のうち10,000で保存・停止
.\.venv\Scripts\python.exe -m learning_2048.training.cli train --config configs/dqn-initial.json --output runs/phase1-initial --stop-at 10000

# 別プロセスから残り10,000を再開
.\.venv\Scripts\python.exe -m learning_2048.training.cli resume --checkpoint runs/phase1-initial/latest.json --output runs/phase1-initial-resumed
```

実験ディレクトリーが既に存在すると拒否します。今回の実験は上記の名前でローカルに保存済みです。
再現実験には`--output`で新しい名前を指定し、再開時の`--checkpoint`も対応する名前に変えてください。
`--stop-at`は総予定操作数を変えず、学習開始後かつ4操作単位の更新完了点で停止します。
指定しなければ予定操作数まで学習します。

観測は16マスを`空白→0、タイル2**k→k/16`へ変換したfloat32です。
1/16刻みなので、2〜2**62の有効なint64タイルを丸め誤差なく復元できます。
負数・1・2の冪以外・NaN・無限大・形状違いなどは変換時に拒否します。
モデルはこの変換だけを入力にし、盤面の攻略指標や行動マスクは追加していません。

学習報酬の既定値は`合体得点 × 0.01 + 無効操作時だけ(-0.1)`です。
`reward_scale`と`invalid_penalty`は設定可能で、無効操作ペナルティは0にもできます。
元のゲームの得点・報酬は変更せず、`score` / `raw_reward` / `raw_return`と
`learning_reward` / `learning_return`を別々に記録します。
最大2,000操作または無効操作32連続でラッパーが`truncated=True`にします。
勝利・手詰まりは元の環境の`terminated`で、両者を分離してログに残します。
無効操作を有効な方向に置き換える処理はありません。

| 用途 | 環境シード |
| --- | --- |
| スモーク学習 | 10,000,000からエピソードごとに増加 |
| 初期実験の学習 | 20,000,000からエピソードごとに増加、再開でも継続 |
| 検証・best選択 | 10,000〜10,019、固定20ゲーム |
| 最終比較 | Phase 0の0〜99、固定100ゲーム |

学習環境は1,000万未満のシード指定と任意のresetシード上書きを拒否します。
独立環境で定期検証し、元のゲームの平均得点だけでbestを選びます。同点なら先のモデルを維持します。
検証は学習のPython / NumPy / PyTorch乱数状態を消費しません。
最終100ゲームは学習・best選択には使用せず、CLIで`--split final`を指定した場合だけ評価します。

## 保存・再開・推論

`runs/<実験>/checkpoints/step-XXXXXXXXX/`は更新を完了した時点の変更しないスナップショットです。
`latest.json`は直近、`best.json`は検証最良のスナップショットを指す独立した参照です。
両者が同じ時点を指す場合もあり、bestが後のlatestで上書きされることはありません。
各スナップショットには以下を保存します。

- `model.zip`: オンライン/ターゲットネット、optimizer、DQNの進捗・探索設定
- `replay.pkl`: リプレイ内容、書込み位置、終了・打ち切りフラグ
- `state.pkl`: 盤面、得点、環境と行動空間の乱数、エピソード進捗、VecEnv、Python/NumPy/PyTorch乱数、best選択状態
- `config.json`, `manifest.json`: 設定、各ファイルSHA-256、実行版・ソースハッシュ

再開時はファイルの破損、Python・依存版・ソースの不一致を検出します。
通常のSB3読込では行動空間の乱数が再初期化されるため、復元した環境と再接続しています。
保存タイミングも、SB3のステップcallback内ではなく、遷移のバッファ追加と勾配更新の完了後です。
短い同一設定の連続実行と中断・再開を比較し、重み・リプレイ・環境状態の一致を検証しています。
別プロセスでの再開もテストし、初期実験でも10,000→20,000の再開を実施しました。

総予定操作数を明示的に増やす場合は次の形式です。これは手順例で、今回の実験では実行していません。

```powershell
.\.venv\Scripts\python.exe -m learning_2048.training.cli resume --checkpoint runs/phase1-initial-resumed/latest.json --total-timesteps 40000 --output runs/phase1-extension
```

総予定操作数を増やすと探索率スケジュールの時間軸が変わるため、最初から40,000を予定した学習と
完全一致するとは限りません。それ以外の設定変更は再開時に拒否します。
同じ予定内の再開でも、異なるCPU・OS・ライブラリやソース変更をまたぐビット単位の一致は保証しません。
wall time、メモリ測定、ログ時刻の一致も対象外です。急な停止では最後に完全保存したcheckpointから再開し、
その後の未保存操作を再実行します。未完の保存ディレクトリーや失敗ログは削除しません。
再開先から親実験のbestを参照する場合があるので、親実験も元の場所に保持してください。
pickle/cloudpickleを含むため、自分で作った信頼できるチェックポイントだけを読み込んでください。

推論のみの最終評価と、同じ打ち切り条件のランダム比較:

```powershell
.\.venv\Scripts\python.exe -m learning_2048.training.cli evaluate --checkpoint runs/phase1-initial-resumed/best.json --split final --output runs/phase1-final-dqn.json
.\.venv\Scripts\python.exe -m learning_2048.training.cli evaluate --random --config configs/dqn-initial.json --split final --output runs/phase1-final-random.json
```

上記の結果も保存済みです。再評価時は新しい出力名を指定します。
`evaluate`は学習環境やoptimizer更新を実行しません。
最終比較は両方策に同じ2,000操作/無効32連続上限を適用します。
Phase 0の元の評価上限は100,000操作ですが、今回のランダム100ゲームは打ち切り0で、
元の基準と全ゲームの得点・最大タイル・操作数が一致しています。

`episodes.jsonl`は学習中の各完了ゲームの得点・最大タイル・勝利・長さ・生報酬・学習報酬・
打ち切りを記録します。`validation.jsonl`は検証全ゲームと集計、loss・探索率・更新数を記録します。
`events.jsonl`は開始・checkpoint・完了・失敗のtraceback、`summary.json`は実行区間の集計です。
学習の終点で未完のゲームは完了ゲーム統計には加えず、状態として保存します。
再開区間のログは別ディレクトリーに追加し、前のログを上書きしません。

## Phase 1の初回実験結果

| 実験 | 操作数 | 学習処理時間 | 検証best平均得点 | 検証best最大タイル |
| --- | ---: | ---: | ---: | ---: |
| スモーク | 5,000 | 3.332秒 | 226.0 | 64 |
| 初期実験（2プロセスの合計） | 20,000 | 11.996秒 | 214.8（15,000時点） | 64 |

処理時間にはモデル準備・検証・保存を含み、Python起動・importは含みません。
初期実験のプロセスメモリピークは約321MiBでした。

| 最終100ゲーム | 平均得点 | 最大タイル | 2048達成率 | 打ち切り |
| --- | ---: | ---: | ---: | ---: |
| DQN（検証で選択した15,000時点） | 134.60 | 64 | 0% | 98 |
| 同条件ランダム | 1180.92 | 256 | 0% | 0 |

今回のDQNではランダム方策を上回る改善を確認できませんでした。
20,000時点の検証平均得点は62.0へ低下しており、その結果も保持しています。
スモークの数値が初期実験より高いことは、学習シードと探索の時間軸が異なるため単純比較できません。
学習中は探索を含むため、その得点をgreedy推論の性能と混同しないでください。

小さな検証履歴・測定値・ログハッシュは
[`artifacts/phase1/experiment-summary.json`](artifacts/phase1/experiment-summary.json)、
詳細な設計と制約は[`docs/phase1-report.md`](docs/phase1-report.md)に保存しています。
モデルと全ログはGit対象外の`runs/`に保持しています。失敗した実験の結果を消す処理はありません。
Phase 0の基準再現スクリプトは、当時記録した全ソースのハッシュを引き続き照合し、
Phase 1で増えたファイルだけを比較対象外にしています。

最終検証は**88 passed**（Phase 0の47件＋追加41件）、ruff check / format成功、
Phase 0の100ゲーム再現成功です。実行コマンドは上記「検証とベースラインの再現」と同じです。

## Phase 1.1: 停滞診断と合法操作DQN

この節より前のPhase 1実験は履歴です。基準コミットは`7cfc979`で、
`src/learning_2048/`、原作コード、既存モデル・ログ・基準JSONは変更していません。
新実装は`src/learning_2048_phase11/`に配置し、既存チェックポイントのソース照合・復元も維持します。
依存の追加・更新はなく、専用Python 3.12.12 / CPU版PyTorchの構成を継続します。

旧bestの履歴100ゲームを再測定すると、無効操作は**3,136 / 5,691操作（55.10%）**、
同一盤面で同じ操作を繰り返した回数は3,038でした。
**98件の打ち切りすべてが無効操作32連続**で、自然なゲームオーバーは2件でした。
観測・行動番号・探索・リプレイ・TDターゲット・保存復元に実装不整合は見つかりませんでした。
詳細な行動分布、Q値・loss・報酬、各ゲームの有効操作数は
[`artifacts/phase11/diagnosis.json`](artifacts/phase11/diagnosis.json)に記録しています。

SB3 2.7.0のDQNには行動マスク用APIがなく、次状態の全4行動から最大Q値を計算します。
内部コードの書換えや多箇所のoverrideは行わず、小さなPyTorch版vanilla DQNを独立実装しました。
これはSB3の拡張モデルではなく、独自の保存形式を持つ別実装です。

- 合法操作とは、原作ルールで移動・合体した結果、盤面が変化する方向です。ルール判定だけを利用します。
- warmupとepsilon探索は合法操作に一様、greedy推論は合法操作内の最大Qを選択します。
- リプレイに実際の次観測と次状態マスク、`terminated`と`truncated`を別々に保持します。
- TDターゲットも合法な次操作だけで最大化し、真の終了だけbootstrapを止めます。
- 真の終了で次マスクが空の場合も有限なターゲットにし、終了していないのに空なら拒否します。
- 行動の別方向への置換や、盤面の評価・方向優先規則は追加していません。推論時もマスクが必須です。

ネット構造、報酬、主要ハイパーパラメーターはPhase 1と揃えていますが、乱数生成器、実装、
学習量も異なります。A/Bの差をマスク単独の因果効果とは解釈しません。
独立実装のテスト・保守が増えるため、SB3の今後の変更が自動反映されない点にも注意が必要です。

実験計画は[`configs/phase11-plan.json`](configs/phase11-plan.json)に固定しています。

| 用途 | シード・予算 |
| --- | --- |
| 短期試験 | 60,000,000から、5,000操作 |
| Bの3学習 | 30,000,000 / 40,000,000 / 50,000,000から、各30,000操作 |
| 独立検証・best選択 | 20,000〜20,019 |
| 新しい最終比較 | 30,000〜30,099、モデル固定後にだけ使用 |
| 旧最終0〜99 | 履歴再現・診断専用、best選択に不使用 |

学習はエピソードごとに開始シードから増加します。短期試験込みで**総95,000操作**が上限です。
短期試験で無効操作0・無効連続打ち切り0を実測しないと、3シード学習のコマンドは拒否します。
短期試験の設定・ソースが変わった場合も再検証を要求します。
全学習でCPU計算2スレッド、interop 1スレッド、単一環境、リプレイ20,000件を使用します。

```powershell
# 初回のみ: 新パッケージを含め専用venvへ同期
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1

# 旧モデルとリプレイの短時間診断（旧ファイルは読み取りだけ）
.\.venv\Scripts\python.exe scripts/diagnose_phase11.py

# 合格条件付きの短期試験 → 3シード学習 → 新しい最終評価
.\.venv\Scripts\python.exe scripts/experiment_phase11.py pilot
.\.venv\Scripts\python.exe scripts/experiment_phase11.py train
.\.venv\Scripts\python.exe scripts/experiment_phase11.py final

# 診断・実験を小さなJSONに集約し、旧成果物のハッシュも照合
.\.venv\Scripts\python.exe scripts/summarize_phase11.py
```

上記の既定出力先には今回の結果が存在します。再実行時は診断に`--output runs/別名`、
実験各段階に共通の`--root runs/別名`、要約に対応する`--root`・`--diagnostic`・
`--output artifacts/別名`を指定してください。同じ実行先・結果への上書きは拒否します。
`final`は全Bモデルの選択先とハッシュを先に固定してからA〜Dを評価し、再学習・再選択はしません。
新しい研究の保留セットには、今回使用済みの30,000〜30,099以外を用意してください。
旧モデルを含まない新しいcheckoutでは、先にPhase 1の学習・評価手順で`runs/phase1-*`を再生成します。

| 新規100ゲーム・各方策 | 平均得点 | 最大タイル | 2048達成率 | 打ち切り率 |
| --- | ---: | ---: | ---: | ---: |
| A: Phase 1既存DQN（無変更） | 146.44 | 64 | 0% | 98% |
| B: 合法DQN、学習seed 30,000,000 | 2150.84 | 512 | 0% | 0% |
| B: 合法DQN、学習seed 40,000,000 | 2482.08 | 512 | 0% | 0% |
| B: 合法DQN、学習seed 50,000,000 | 2438.16 | 512 | 0% | 0% |
| C: 従来の4方向ランダム | 1109.60 | 256 | 0% | 0% |
| D: 合法操作ランダム | 1045.00 | 256 | 0% | 0% |

Bの学習seedごとの平均得点の平均は**2357.03**、標本標準偏差は179.91（3シード、信頼区間ではありません）。
Bは全300ゲームで無効操作0です。A/Cは学習・推論とも4方向、Bは探索・推論・ターゲットすべて合法限定、
Dは推論を合法限定にしています。すべて同じ観測・報酬・新規評価シード・2,000操作/無効32連続上限です。
Aは保存済みの1学習モデルを固定比較し、今回の3学習シードはBに使用しています。

短期試験は5.394秒、3シード学習は24.741 / 23.703 / 23.852秒、合計77.690秒でした。
検証・保存を含み、起動・importは除きます。メモリピークは約334MiBでした。
bestは各25,000 / 30,000 / 5,000時点で、後半の悪化も保存しています。

無効操作停滞とランダム未満の得点は改善しましたが、2048攻略には至っていません。
追加の検証用対照では、**未学習のマスク付きNN**も1609.4 / 2040.8 / 2649.8点でした。
初期ネットの方向への偏りだけでも高得点になり得るため、今回の得点上昇だけで強化学習の寄与は断定できません。
この対照は最終評価後の検証シードだけで実施し、モデルの再選択には利用していません。

全ログとモデルはGit対象外の`runs/phase11*`に保持します。Gitには小さな集計・監査値・ハッシュだけを保存します。
[`比較結果`](artifacts/phase11/comparison.json)、[`未学習対照`](artifacts/phase11/untrained-validation.json)、
[`Phase 1.1報告`](docs/phase1.1-report.md)を参照してください。

Phase 1.1の最終検証は**104 passed**（既存88＋追加16）、ruff check / format成功、
Phase 0の100ゲーム再現成功です。Phase 1の旧成果物は全ハッシュ一致・full checkpoint復元も確認しています。

## Phase 1.2: 強化学習の寄与を同一初期重みで検証

基準は`b97628f`。既存のゲーム・合法操作・Phase 0/1/1.1パッケージと成果物は変更せず、
`learning_2048_phase12`を追加しています。依存は従来の固定版をそのまま使います。

- A: 合法操作の一様ランダム。
- B: 5種類の初期化NN。各C/Dと同一初期重みを固定。
- C: Bから始め、既存masked DQNで重み更新する群。
- D: Cと同じ構造・探索・環境操作・リプレイ・TD計算で、重み更新だけ無効化した群。

全NNの推論は合法マスク付きgreedy、同じゲームseedで比較します。
C/Dは同じepsilonスケジュールと初期乱数で学習中の探索を行いますが、Cの重み変更後も同じ軌跡を強制しません。
更新なし対照DがBの重み・全ゲーム推論と一致しない場合は実験を中断します。

計画は[`configs/phase12-plan.json`](configs/phase12-plan.json)に事前固定します。
検証は40,000〜40,049、未使用の最終評価は50,000〜50,099、学習seedは
100,000,000 / 200,000,000 / 300,000,000 / 400,000,000 / 500,000,000です。
過去の最終0〜99・30,000〜30,099を選択や調整に使いません。
各seedでCは最大50,000学習操作、Dは同数の更新なし環境操作を行います。
0 / 5,000 / 20,000 / 50,000で同じ検証セットを評価し、全checkpointを保持します。

主比較は**固定50,000のC－同じ初期重みB**です。検証best（0時点も候補）は副次比較に分けます。
最終評価前に全モデルとハッシュを固定し、最終評価コマンドは出力先の再使用を拒否します。
評価中は重みを更新せず、評価前後で重みハッシュも検査します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
.\.venv\Scripts\python.exe scripts/experiment_phase12.py smoke
.\.venv\Scripts\python.exe scripts/experiment_phase12.py train
.\.venv\Scripts\python.exe scripts/experiment_phase12.py final
.\.venv\Scripts\python.exe scripts/analyze_phase12.py
```

スモークは別seedでC/D各256操作です。合格と同一計画・ソースが必要で、合格しないと本試験へ進めません。
CPU計算2スレッド・interop1、各対でRSS 1GiB・増加256MiB・壁時計240秒を上限とし、
NaN・無限大・無効操作・異常な重み変更でも中断してログを残します。
追加の学習延長・ハイパーパラメーター探索は行いません。
既定出力先が存在する場合、各実験コマンドに共通の`--root runs/新しい名前`、
分析に同じ`--root`と`--output artifacts/新しい名前`を指定します。既存結果は上書きしません。
今回使った最終セットを再調整に使わず、次の研究では新しい保留seedを準備してください。

平均・中央値・得点分布・最大タイル・128/256/512/1024/2048到達率・無効操作率・
打ち切り率・長さ・実行時間を保存します。対応する学習前後の得点差について、
5学習seedの平均差のt95区間と、共通ゲームseedの相関を保つcrossed bootstrap区間を分けて報告します。
500件を独立と扱う信頼区間ではありません。方法と小標本の制約は
[`Phase 1.2報告`](docs/phase1.2-report.md)に記載します。

5seed×50,000学習操作を完了し、Dも同数の更新なし環境操作を実施しました。
全対の壁時計合計405.06秒、Cの操作・更新等175.55秒、最大観測RSS約276MiBで、異常中断はありませんでした。

| 最終評価 | 平均得点 | 中央値 | 最大タイル | 2048到達率 |
| --- | ---: | ---: | ---: | ---: |
| A 合法ランダム | 1091.16 | 1136 | 256 | 0% |
| B 未学習NN | 1817.47 | 1614 | 512 | 0% |
| C 固定50,000 | 1810.90 | 1580 | 1024 | 0% |
| D 更新なし | 1817.47 | 1614 | 512 | 0% |
| C 検証best（副次） | 2166.31 | 1924 | 1024 | 0% |

全群の無効操作・打ち切り率は0%。B/Dは各ゲームで完全一致しました。
主比較C−Bは**−6.58点、学習seed t95区間[-897.43, 884.27]**、
交差bootstrap区間[-637.96, 520.64]で、正の学習寄与は確認できませんでした。
3seedは改善、2seedは悪化し、学習seed間の差の標準偏差は717.46点でした。
未学習NNでも合法ランダムより高得点であり、得点水準だけでは強化学習の成果とは言えません。

検証bestの副次比較は+348.84点ですが、t95区間[-153.60, 851.28]と
交差bootstrap区間[51.93, 728.14]で判断が一致せず、0時点を選んだ2seedも含みます。
主比較をこの結果に置き換えて成功とは扱いません。学習効果が存在しないという証明でもありません。

結果と不確実性は[実施報告](docs/phase1.2-report.md)、
[全指標・統計要約](artifacts/phase12/study-summary.json)、
[対応するゲーム別得点差](artifacts/phase12/paired-score-differences.json)に保存しました。
旧成果物130件のハッシュを保持し、モデルと全ログはGit対象外の`runs/phase12/`に残しています。
次はone-hot観測や価値推定の安定化を一要因ずつ、新しい保留seedと複数学習seedで比較する必要があります。
今回の最終セットを再調整に使う追加実験は実施していません。

![学習前後の対応差と得点分布](artifacts/phase12/learning-contribution.png)

最終検証は**122 passed**（既存104＋追加18）、ruff check / format成功。
Phase 0/1/1.1のコード・成果物と再現性を維持しています。

## Phase 1.3: 入力スケールとDouble DQNの独立比較

基準コミットは`69d8dd1`です。既存コード・ゲームルール・合法操作判定・成果物を変更せず、
新パッケージ`learning_2048_phase13`で診断と比較を実施します。依存の追加・更新はありません。

現行表現は既に`2**k→k/16、空き→0`です。A1のlog₂は`2**k→k`なので、
**情報量の変更ではなく、同じ16入力のスケールを16倍にする比較**として扱います。
ネット構造128×128、報酬、探索、学習率、更新頻度は共通です。

| 条件名 | 比較条件 | NN入力 | TDターゲット |
| --- | --- | --- | --- |
| baseline | A0とB0を共有 | log₂/16 | 現行DQN |
| log2 | A1 | log₂ | 現行DQN |
| double | B1 | log₂/16 | Double DQN |

全条件の初期重みを同一にし、warmupの1000操作はリプレイ全内容の一致も検査します。
Double DQNはオンラインNNで合法な次方向を選び、ターゲットNNで値を評価します。
真の終了はbootstrap停止、打ち切りは継続し、終端の空マスクも有限な値にします。
log₂とDoubleの同時適用は拒否します。

公開APIとリプレイは従来の正規化表現を維持し、A1のネット入力直前でだけ変換します。
保存時は入力形式・スケール・アルゴリズム・条件名を保持し、条件違いでの読込を拒否します。
旧モデルは旧ローダーを使用します。変換の可逆性、旧Baseline更新との数値的一致、
保存前後の推論一致をテストしています。

診断では、未学習NNの方向分布、16位置プローブ、回転後の方向、Q分布、全24固定方向優先順を記録します。
固定方策は診断専用で、学習データや学習AIには組み込みません。
診断20ゲームで合法ランダム1058.2点、固定優先順全24の平均1847.79点でした。
未学習NNは特定方向を約72〜75%選び、200抽出盤面で固定優先順と97〜100%一致しました。
高い得点の一部は学習ではなく固定された方向選好で説明でき、全初期化がランダムを上回るわけでもありません。

計画は[`configs/phase13-plan.json`](configs/phase13-plan.json)に固定しています。

| 用途 | シードと予算 |
| --- | --- |
| 診断 | 60000〜60019 |
| 独立検証・主比較 | 61000〜61049 |
| 最終用の予約 | 62000〜62099、今回は未使用 |
| 共通学習seed | 700,000,000 / 800,000,000 / 900,000,000 / 1,000,000,000 / 1,100,000,000 |
| 小規模スモーク | 1,200,000,000、256操作×3条件 |

各条件・各seedは最大100,000操作、3条件合計1,500,000操作です。
0 / 10k / 25k / 50k / 100kで同じ50検証ゲームをgreedy評価します。
対応するNN更新回数は0 / 2250 / 6000 / 12,250 / 24,750です。
主判定は固定100kとし、各条件自身の初期化との差、学習後Baselineとの差、
初期化の差を差し引いた改善量を区別して保存します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
.\.venv\Scripts\python.exe scripts/experiment_phase13.py diagnose
.\.venv\Scripts\python.exe scripts/experiment_phase13.py smoke
.\.venv\Scripts\python.exe scripts/experiment_phase13.py train
.\.venv\Scripts\python.exe scripts/analyze_phase13.py
```

既定の出力先には今回の結果があります。再実行には全実験段階で同じ`--root runs/新しい名前`、
分析では同じ`--root`と`--output artifacts/新しい名前`を指定します。既存先は上書きしません。
スモーク合格と同一ソース・条件でなければ本試験を拒否します。
CPU計算2スレッド・interop1、1seedの3条件群でRSS 1GiB、開始後増加256MiB、壁時計600秒を上限とします。
NaN/Inf、非有限勾配、無効操作でも中断し、失敗ログは保持します。

各更新のQ・TD誤差・loss・clip前後勾配、各ゲームの得点・タイル・終了状態、
環境・乱数・リプレイ・全checkpointとハッシュをGit対象外の`runs/phase13/`に保存します。
ゲーム単位の対応bootstrapと、5学習seedの対応平均差t95区間を区別します。
Baseline比較2件、初期化比較3件には各比較族のBonferroni調整区間も併記します。
5seedの小標本であり、区間が0を含む結果を「効果なし」と断定しません。

5seed×3条件×100,000操作を完了しました。以下は共通の独立検証50ゲーム×5学習seedでの100k結果です。

| 条件 | 平均得点 | 中央値 | 自身の0操作との差 | 100k Baselineとの差 |
| --- | ---: | ---: | ---: | ---: |
| Baseline（A0/B0） | 2042.26 | 1656 | +375.10 | — |
| log₂（A1） | 1716.30 | 1492 | +389.17 | −325.95 |
| Double（B1） | 2297.70 | 1886 | +630.54 | +255.44 |

全条件で最大タイル512、2048達成率・無効操作率・打ち切り率0%でした。
Baselineとの差の学習seed単位t95区間はA1 [−681.36, 29.45]、B1 [−410.02, 920.90]、
比較族2件の調整後はそれぞれ[−773.39, 121.49]、[−582.34, 1093.22]です。
**観測変更・Double DQNの正の寄与も、安定した正の学習効果も確認できませんでした。**
DoubleがBaselineを上回ったのは3/5seedです。A1は全5seedで下回りましたが、
初期方策も平均340.02点低く、学習による改善量の差は+14.06点にとどまりました。
自己初期化比は全条件3/5seedで改善し、全条件の信頼区間が0を含みます。

本試験は合計1,500,000環境操作・371,250更新、壁時計1199.86秒、最大RSS280.87MiBでした。
NaN・異常中断はなく、勾配clipも発生していません。最終用62000〜62099は未使用です。
モデルと全ログを保持し、旧成果物328件のハッシュと旧モデル900ゲームの一致を確認しました。
最終検証は**141 passed、ruff check / format成功**、Phase 0の固定100ゲームも再現しました。

判定・不確実性・次の改善案は[Phase 1.3報告](docs/phase1.3-report.md)、
全統計と追跡情報は[結果要約](artifacts/phase13/study-summary.json)、
ゲーム別の差は[対応差データ](artifacts/phase13/paired-differences.json)にあります。

![Phase 1.3の学習曲線と対応差](artifacts/phase13/learning-curves.png)

## Phase 1.4: Afterstate TD LearningとN-Tuple Network

基準は`c808612`です。既存ゲーム・DQNは維持し、独立した`learning_2048_phase14`を追加しました。
Afterstateは既存ルールで移動・合体した直後、新規タイルが出る前の盤面です。
行動値を`合体得点 + 学習したAfterstate価値`として合法方向から選びます。
学習前の対照も合体得点を比較するため、合法ランダムとは別の方策です。

表現は空き0、タイル2**kをkとするlog₂整数です。
横4本・縦4本・2×2全9個の計17パターンの重み表をゼロで初期化し、TD(0)で更新します。
表の和に対する学習率0.1、割引率1、合体得点のみの報酬に固定しました。
同点は一様乱数で選び、固定方向の優先順や対称性による重み共有はありません。
2048で終了する実験なので、タイル値0〜2048を損失なく表す12値の表を使います。
原作の継続プレイ・2048を超えるタイルに対応する旧環境は変更していません。

[参考論文](https://mszubert.github.io/papers/Szubert_2014_CIG.pdf)
（Szubert & Jaśkowski, 2014; DOI: 10.1109/CIG.2014.6932907）を基にした独立実装で、
論文のゲーム数・評価条件・性能を再現したものではありません。
CPU高速化用にNumba 0.62.1とllvmlite 0.45.1を追加し、既存依存の版は維持しています。
高速な移動参照表は既存合体関数から生成し、タイル生成の乱数順・セル列挙順を含めて旧環境と照合します。

固定計画は[phase14-plan.json](configs/phase14-plan.json)です。
学習seedは1,300,000,000 / 1,400,000,000 / 1,500,000,000 / 1,600,000,000 / 1,700,000,000、
独立検証は71000〜71049、予約最終セット72000〜72099は未使用です。
過去の最終セットも選択・調整には使いません。
評価は0 / 1000 / 5000 / 10000 / 25000 / 50000ゲームで、主比較は固定50,000とゼロ初期化との差です。
Phase 1.3の5つのBaseline固定100kモデルも同じ検証セットで読み取り評価しますが、
学習量と価値表現が異なる参考比較として扱います。

```powershell
# Python 3.12.12専用venvにlockどおり同期
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1

# 旧成果物のハッシュを読み取り保存（新しい実験先の準備）
.\.venv\Scripts\python.exe scripts/prepare_phase14.py

# 100ゲームの単一seed試験。50ゲームで保存・復元し完全一致を確認
.\.venv\Scripts\python.exe scripts/experiment_phase14.py smoke

# 全5seedを0 / 1000 / 5000 / 10000で評価・保存
.\.venv\Scripts\python.exe scripts/experiment_phase14.py train --until 10000

# 処理時間・資源の確認後、10k保存モデルから50kへ再開
.\.venv\Scripts\python.exe scripts/experiment_phase14.py train --until 50000

# 合法ランダム、更新なしN-Tuple、旧DQNを共通検証seedで評価
.\.venv\Scripts\python.exe scripts/experiment_phase14.py references
.\.venv\Scripts\python.exe scripts/analyze_phase14.py
.\.venv\Scripts\python.exe scripts/verify_phase14.py
```

既定の出力先には今回の結果が存在します。再実行は各コマンドに共通の`--root runs/新しい名前`、
分析には同じ`--root`と`--output artifacts/新しい名前`を指定します。
保存/旧環境の検証にも同じ`--root`と`--output artifacts/新しい名前/verification.json`を指定します。
参考比較と旧モデル再現の検証には、保存済みの`runs/phase13/`のモデル・検証結果が必要です。
既存のモデル・評価ファイルの上書きは拒否します。
各段階は事前計画・ソース・依存の一致を確認し、スモーク合格前の学習を拒否します。
全5seedの10k完了前に50kへ延長することも拒否します。
Numbaは単一スレッド、各seedの段階ごとに900秒・RSS768MiBを上限とし、非有限値では中断してログを残します。

保存モデルの読込と推論のみの実行例です。

```python
from pathlib import Path
from learning_2048_phase14.experiment import load_verified

model = load_verified(Path("runs/phase14/seed-1300000000/game-050000.npz"))
result = model.episode(71330)  # learning=Falseが既定。重みは変わらない
print(result["score"], result["max_tile"], result["won"])
```

再開はゲーム境界単位です。次のゲームseedは`学習seed + 完了ゲーム数`、
タイル生成と方策の乱数列はそのseedから復元するので、隠れたグローバル乱数状態を持ちません。
同じCPU・固定依存で、保存・復元後の行動列・全重みの一致を検証しています。
ゲーム途中の復旧や異なるCPU・LLVM版でのビット一致は保証していません。
モデル・全ゲームログはGit除外の`runs/phase14/`に保存します。

5seed×50,000ゲームを完了し、**独立検証セット上で正の学習効果を確認しました。**

| 共通検証セット | 平均得点 | 中央値 | 最大タイル | 2048達成率 |
| --- | ---: | ---: | ---: | ---: |
| A 合法ランダム | 1051.84 | 1036 | 256 | 0% |
| B 未学習N-Tuple | 1936.64 | 1900 | 256 | 0% |
| C 学習済みN-Tuple 50k | 19874.61 | 20556 | 2048 | 29.6% |
| D Phase 1.3 DQN固定100k（参考） | 2011.87 | 1776 | 512 | 0% |

C−Bは全5seedで正、平均**+17,937.97点**、学習seed単位t95区間**[16,858.43, 19,017.50]**、
学習seedとゲームseedのcrossed bootstrap 95%区間**[16,804.52, 19,076.10]**でした。
2048達成率は22〜48%とseed差があり、全体29.6%のseed単位t95区間は[16.53%, 42.67%]です。
主比較は同じゼロ初期化と即時合体得点を使うC−Bです。
DQNとは学習操作数が約511倍異なるため、同じ学習予算での優位性の証拠とは扱いません。

25万ゲーム・255,725,820操作の学習処理は527.03秒（約474ゲーム/秒）、
検証・保存を含む壁時計合計533.63秒、最大RSS112.95MiBでした。
モデルは重み約1.35MiB、圧縮保存約0.74〜0.75MiBです。異常中断・NaN・打ち切りはありません。
pytest **172件PASS**、ruff check / format成功、Phase 0の100ゲームも再現しました。
既存635成果物のハッシュ、旧DQN750ゲーム、全新保存モデル1500ゲームの再推論、
学習済み方策50ゲームの既存環境での再生が一致しました。

条件・全結果・不確実性・残課題は[Phase 1.4報告](docs/phase1.4-report.md)、
[統計要約](artifacts/phase14/study-summary.json)、[対応差](artifacts/phase14/paired-differences.json)に保存しています。
予約最終セットは未使用です。次の課題は達成率と学習の安定性を改善し、予算を揃えた比較と未使用データで確かめることです。

![Phase 1.4の学習曲線](artifacts/phase14/learning-curves.png)

## Phase 2: ブラウザ実戦・AI観戦

固定済みの原作コミット`478b6ec346e3787f589e4af751378d06ded4cbbc`をローカルで動かし、
PlaywrightのChromiumで矢印キーを送ります。別パッケージ`learning_2048_browser`の追加で、
既存ゲーム・学習コードとモデルは変更していません。Python標準HTTPサーバーとHTML/JavaScriptを使い、GUIフレームワークは追加していません。

プロジェクトルートのPowerShellで実行します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/install_browser.ps1
.\.venv\Scripts\python.exe scripts/watch_phase2.py
# 同じ起動: .\.venv\Scripts\watch-2048.exe
```

ブラウザは表示ありで開き、最初は一時停止しています。
「再生」「一時停止」「1手進める」「再生間隔」「新しいゲーム」「観戦を終了」をパネルから操作できます。
スコア・最大タイル・AI操作回数・選んだ方向・勝利/敗北を表示します。
一時停止・終了は進行中の一手を完了してから反映します。
2048到達時は自動停止し、任意で「2048の先を手動で遊ぶ」を選べます。
既存モデルの値域を保つため、継続は手動のみです。
ブラウザを閉じる、終了ボタン、または実行コンソールのCtrl+Cで、所有するブラウザプロセスとローカルサーバーを終了します。

既定モデルは`runs/phase14/seed-1300000000/game-050000.npz`です。
Phase 1.4の既存検証データで、5つの固定50kモデル中の平均得点が最も高いモデルを選んでいます。
ブラウザの実戦結果や最終評価セットによる再選択はしません。
モデルと対応する`checkpoint-050000.json`はGit対象外なので、新しいcheckoutではPhase 1.4の保存手順で生成するか、
手元の保存モデルを`--model パス`で指定します。重みは読み取り専用にして動かします。

```powershell
# アニメーションを保った表示ありの1ゲーム自動実行（完了後に閉じる）
.\.venv\Scripts\python.exe scripts/watch_phase2.py --games 1 --interval-ms 0 --max-seconds 900

# 画面描画だけを高速化した、表示なしの複数ゲーム動作確認
.\.venv\Scripts\python.exe scripts/watch_phase2.py --headless --fast-render --games 2 --interval-ms 0 --max-seconds 600

# 既存172件を含む全テスト。Chromiumのインストールが必要
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
```

新規セッションは`runs/phase2/sessions/日時-識別子/`へ保存します。
`--output runs/phase2/別名`でも指定でき、既存先の上書きを拒否します。
`events.jsonl`に全操作前後の盤面・得点・行動値・生成タイル・照合結果、`summary.json`に結果・モデルハッシュ・終了処理、
`spectator.png`に最後の画面を残します。モデル・全ログ・ブラウザ本体（`.tools/playwright/`）はGit除外です。
`--max-moves`（既定2000）や`--max-seconds`による停止は、ゲームの勝利/敗北と別の理由で記録します。

原作全33ファイルを別ディレクトリ`third_party/2048-browser/`へ同一バイトで保存し、MITライセンスと著作権表示を保持しています。
配信するHTMLに別の読み取り専用アダプターを挿入し、非公開のGameManager参照から16マスと状態のコピーだけを返します。
DOMの合体タイルの重複を盤面とみなすことはありません。
元の操作・乱数・得点計算は変更せず、各操作の移動・合体結果に2または4が1個生成されたことをPythonで照合します。
タイルの描画完了を待ち、状態の矛盾・想定外の手動操作・観測失敗は安全停止します。
AIの操作中はパネルを使い、ゲーム内のキーやNew Gameを直接操作するときは、この照合により停止する場合があります。

実Chromiumで**4ゲーム・3,419操作**を完走し、全遷移と保存モデルの推論が一致しました。
通常描画・表示ありのゲームは**19,384点、最大1024、1,054操作**でした。
他の3ゲームは9,252 / 16,056 / 13,504点で、今回の4ゲームに2048達成はありません。
原作Math.randomは無変更・シード設定なしで、これらは実戦動作の確認です。学習性能の新しい最終評価とは扱いません。

最終検証は**201 passed（既存172＋追加29）**、ruff check / format成功です。
既存741成果物のハッシュ、モデルのファイル/重み不変、全セッションのサーバー終了と所有プロセス残存0を確認しました。
構成・制限・全結果は[Phase 2報告](docs/phase2-report.md)、[ブラウザ動作記録](artifacts/phase2/browser-report.json)にあります。

![AI観戦画面](artifacts/phase2/spectator.png)

## Phase 3A: 50kから100kへの追加学習と安定性評価

基準は`a104b4e`です。Phase 1.4の5シードの保存済み50,000ゲームモデルから、
それぞれ100,000ゲームへ延長します。学習率0.1、割引率1、17個の4マスパターン、
float32重み、報酬、greedy・一様同点選択、2000操作上限と2048での終了は全て同じです。
旧ゲーム・学習・DQN・観戦機能は変更せず、`learning_2048_phase3a`を追加しました。

[固定計画](configs/phase3a-plan.json)で全条件を事前登録します。
共通検証は新規の81000〜81199の200ゲーム、予約最終82000〜82099は未使用です。
過去の最終セットも使いません。50kを含め全モデルをこの共通検証セットで評価するため、
過去フェーズの別セットの得点とは直接比較しません。
主比較は固定100k−50kの得点と2048達成率、75kは中間の記述比較です。

```powershell
# プロジェクトルート、専用Python 3.12.12環境で実行
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
.\.venv\Scripts\python.exe scripts/experiment_phase3a.py register
.\.venv\Scripts\python.exe scripts/experiment_phase3a.py smoke
.\.venv\Scripts\python.exe scripts/experiment_phase3a.py train
.\.venv\Scripts\python.exe scripts/analyze_phase3a.py
.\.venv\Scripts\python.exe scripts/verify_phase3a.py
```

入力は`runs/phase14/seed-各seed/game-050000.npz`と対応JSONです。
出力は新しい`runs/phase3a/seed-各seed/`で、50kモデルを同一バイトでコピーし、
75k・100kはそれぞれ`game-075000.npz`・`game-100000.npz`として別保存します。
登録・スモークの出力先は上書きを拒否します。再実行時は各段階に共通の`--root runs/新しい名前`、
分析に同じ`--root`と`--output artifacts/新しい名前`、検証に同じ`--root`と`--output artifacts/新しい名前/verification.json`を指定します。

学習コマンドの再実行は、完了したseed/区間を検証してスキップし、最後の25k区間境界から再開します。
失敗ログは保持し、ゲーム途中からの復旧は行いません。
CPUはNumba単一スレッド、各25k区間を900秒・RSS768MiB以内で実行し、非有限値や再開不一致で停止します。
各ゲームの履歴・TD誤差要約・資源・設定・モデルハッシュをGit除外の`runs/phase3a/`に保存します。

旧ローダーの50k制限は維持しています。延長モデルは専用ローダーで読みます。

```python
from pathlib import Path
from learning_2048_phase3a.model import load_extended

model = load_extended(Path("runs/phase3a/seed-1300000000/game-100000.npz"))
result = model.episode(81300)  # 推論のみ。学習・検証・最終セットとは別の例示seed
print(result["score"], result["max_tile"])
```

重み・学習率・完了ゲーム/操作/更新数を復元し、次ゲームのPCG64を`学習seed＋完了ゲーム数`から再構成します。
方策乱数もそこから独立に生成する旧メソッドをそのまま使い、TD(0)に追加のオプティマイザー状態はありません。
同一CPU・固定依存での完全一致を検証します。異なるCPU/Numba/NumPyの版でのビット一致は保証していません。
観戦機能の既定モデルと旧ローダーは変更していないため、75k/100kの観戦への接続は今回の対象外です。

全5seedの100kまでの延長を完了しました。共通の新しい検証セットでの結果です。

| 時点 | 平均得点 | 中央値 | 512到達率 | 1024到達率 | 2048達成率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50k | 20227.06 | 21002 | 98.8% | 92.1% | 33.9% |
| 75k | 20267.84 | 20936 | 99.1% | 92.0% | 31.5% |
| 100k | 20966.24 | 21486 | 98.9% | 93.7% | 32.0% |

**追加学習による2048達成率の改善は確認できませんでした。**
100k−50kは−1.90ポイント、通常の学習seed単位t95区間[−5.20, 1.40]、
2主指標の調整後は[−6.05, 2.25]ポイントです。達成率が上がったのは2/5seedでした。
得点は全5seedで増え、平均+739.19点、通常t95区間[128.83, 1349.54]でしたが、
事前固定した調整後の区間は[−29.22, 1507.60]で0を含みます。
得点の上昇傾向と、達成率改善の未確認を分けて報告しています。

追加25万ゲーム・278,293,213操作の学習は580.19秒、検証/保存を含む壁時計合計587.58秒、
最大RSS112.79MiBでした。資源異常・NaN・異常中断はなく、
学習1ゲームのみ既定の2000操作上限で打ち切られました（全検証では打ち切り0）。

最終検証は**223 passed、ruff check / format成功**です。
旧749成果物のハッシュ、別プロセスでの全5seedの再開一致、旧50k検証250ゲームと新保存モデル3000ゲームの再現を確認しました。
詳細・seedごとの達成率・全信頼区間・次の候補は[Phase 3A報告](docs/phase3a-report.md)、
[統計要約](artifacts/phase3a/study-summary.json)、[対応差](artifacts/phase3a/paired-differences.json)にあります。
次は追加の独立学習seedで不確実性を減らす比較が候補です。今回は実行していません。

![50k・75k・100kの比較](artifacts/phase3a/continuation-curves.png)

## Phase 3B: 独立5シード追加による再現性検証

基準は`26b6f5f`です。ゲーム・N-Tuple・TD(0)・ハイパーパラメーター・観戦機能を維持し、
新パッケージ`learning_2048_phase3b`で実験と統計・ログ診断を追加しました。依存の追加はありません。

[固定計画](configs/phase3b-plan.json)の新シードは1,310,000,000 / 1,410,000,000 / 1,510,000,000 /
1,610,000,000 / 1,710,000,000です。それぞれ0から100kまで同じ系列で学習し、50kと100kを保存します。
各学習ゲームのseed範囲も旧5シードと重ならないことを検証しています。
最初の10ゲームをスモークとして本学習に算入し、残りを継続するため、学習実行総数は上限の500,000ゲームです。
旧5シードは再学習・再評価せず、Phase 3Aの保存済み200ゲームの結果を使用します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
.\.venv\Scripts\python.exe scripts/experiment_phase3b.py register
.\.venv\Scripts\python.exe scripts/experiment_phase3b.py smoke
.\.venv\Scripts\python.exe scripts/experiment_phase3b.py train
.\.venv\Scripts\python.exe scripts/analyze_phase3b.py
.\.venv\Scripts\python.exe scripts/verify_phase3b.py
```

既定の`runs/phase3b/`には今回の結果があります。再現実行を別途行う場合は、全段階へ共通の
`--root runs/新しい名前`、分析に同じ`--root`と`--output artifacts/新しい名前`、
検証に同じ`--root`と`--artifacts artifacts/新しい名前`を指定します。
登録やスモークの既存先は上書きしません。完了区間の再実行は検証してスキップします。
失敗・途中の学習ログが残った場合は、50万回の学習上限を越える再計算を自動実行せず停止します。
CPU単一スレッド、各区間900秒・RSS768MiB上限、非有限値と状態不整合でも安全停止します。

評価はPhase 3Aと同じ81000〜81199の200ゲームです。研究の最終評価セットは使用しません。
主比較は統合10シードの50k対100kの2048達成率差1件で、実用上の改善幅を+5ポイントと事前に定義しました。
学習seed単位のt95区間（5シードでは自由度4、10シードでは9）と、共通ゲームseedを保つcrossed bootstrap区間を併記します。
得点などの副指標と新旧5シード別の結果は記述比較です。モデルやcheckpointの選択には使用しません。
同じ検証セットを反復使用した探索的追試であり、未使用最終セットでの性能確認とは区別します。

ログ診断では、失敗時の最大タイルと「1024に到達したゲームのうち2048へ到達した割合」を集計します。
共通検証ログには初めて1024に到達した操作番号がないため、到達後の残り操作数は不明です。
総エピソード長から推測して埋めることや、欠けた時刻を再プレイで補完することは行いません。

モデルは旧拡張ローダー`learning_2048_phase3a.model.load_extended`で読めます。
全モデル・全学習ログはGit除外の`runs/phase3b/`、統計・比較図・診断は`artifacts/phase3b/`に保存します。

新5シード各100k、計500,000ゲームを完了しました。旧5シードの保存結果と統合した比較です。

| 学習量 | 平均得点 | 中央値 | 512到達率 | 1024到達率 | 2048達成率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50k | 20049.46 | 20972 | 98.85% | 91.40% | 33.95% |
| 100k | 20765.19 | 21410 | 98.40% | 92.55% | 31.20% |

**2048達成率の改善は再現されませんでした。** 100k−50kは−2.75ポイント、
学習シード単位t95区間は[−4.66, −0.84]、共通ゲーム差も含むcrossed bootstrapは[−7.20, +1.60]ポイントです。
8/10シードで達成率が低下し、新5シードでは5/5が低下しました。
両区間の上限は事前定義した+5ポイント未満で、判定は**B（学習量の効果が小さい）**です。
共通ゲームも含めた区間は0を含むため、未知のゲーム全体での悪化まで断定しません。
得点は平均+715.72点ですが、2048達成率の改善とは分けて扱います。

学習は1,169.33秒（約19.5分）、検証・保存を含む区間合計1,182.69秒、最大RSS111.96MiBでした。
学習・検証とも打ち切り0、NaN・異常中断0で、50万ゲームの上限を守りました。
**246テスト成功、ruff check / format成功**、旧817成果物と保護対象172ファイルの不変、
別プロセスでの11保存状態と新モデル2,000検証ゲームの一致を確認しました。

次は追加学習を続けず、TD(λ)などの方式を条件固定した別実験で比較することを提案します。
全10シードの表・不確実性・診断・実行手順は[Phase 3B報告](docs/phase3b-report.md)、
[統計要約](artifacts/phase3b/study-summary.json)、[対応差](artifacts/phase3b/paired-differences.json)、
[検証記録](artifacts/phase3b/verification.json)に保存しました。

![10学習シードの達成率と対応差](artifacts/phase3b/win-rate-comparison.png)

## Phase 3C: Afterstate TD(λ)の比較

基準は`9a5ff00`です。既存TD(0)・DQN・ゲーム・観戦機能を変更せず、
`learning_2048_phase3c`へ独立した学習器を追加しました。依存関係の追加はありません。
既存17パターン・学習率0.1・割引率1・合法手greedy・同点一様乱数・float32を維持します。
直近32 Afterstateの累積トレース近似を使い、λ=0 / 0.5 / 0.8を比較します。
数式、切り捨て誤差、通常の無限履歴TD(λ)との違いは[アルゴリズム仕様](docs/phase3c-algorithm.md)にあります。

[固定計画](configs/phase3c-plan.json)で既存10学習シード、各λ50k、10k/25k/50k保存、
共通検証81000〜81199、2つの主比較とBonferroni調整を事前固定しました。
TD(0)はPhase 3A/Bの保存済み50k結果を使用し、再学習しません。
実行にはPhase 3A/Bで作成した旧10シードの50kモデルと共通検証200ゲームのcheckpoint JSONが必要です。
5シードのパイロット後、資源・有限値・保存整合性に問題がなければ残り5シードを実行します。
パイロットの得点は進行条件に使いません。過去・予約済みの最終評価セットは使いません。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
.\.venv\Scripts\python.exe scripts/experiment_phase3c.py register
.\.venv\Scripts\python.exe scripts/experiment_phase3c.py smoke
.\.venv\Scripts\python.exe scripts/experiment_phase3c.py pilot
.\.venv\Scripts\python.exe scripts/experiment_phase3c.py remaining
.\.venv\Scripts\python.exe scripts/analyze_phase3c.py
.\.venv\Scripts\python.exe scripts/verify_phase3c.py
# 主比較とは別の、事後的な読み取り専用診断
.\.venv\Scripts\python.exe scripts/diagnose_phase3c.py
```

スモークは各λ1000ゲームに別の保存・再開照合を加え、本学習と分けて記録します。
CPU単一スレッド、各学習区間1800秒・RSS768MiB、非有限値検出で安全停止します。
既存の出力は上書きせず、登録・スモーク・gate・分析の既存先への再作成を拒否します。
完了済みの学習区間は保存モデルと区間記録を確認してスキップし、途中ログのある未完了区間は自動再実行しません。
別の再現実行では全段階に共通の`--root runs/新しい名前`、分析に`--output artifacts/新しい名前`、
検証に`--artifacts artifacts/新しい名前`を指定してください。旧50k入力のパスは固定です。

モデルの再開はゲーム境界のみです。重み・λ・履歴長・設定・カウンターを読み込み、
次ゲームseedと方策seedを既存規則から復元し、ゲーム間の履歴は持ち越しません。

```python
from pathlib import Path
from learning_2048_phase3c.model import TraceTuple

model = TraceTuple.load(Path("runs/phase3c/lambda-0.5/seed-1300000000/game-025000.npz"))
result = model.episode(model.config.seed + model.games, learning=True)  # メモリ上で1ゲーム再開
# 推論のみなら model.episode(81300) 。評価領域・最終評価領域は学習に渡さないこと。
print(result["score"], result["max_tile"])
```

新モデルは独自schemaで、旧ローダーや観戦の既定モデルを置き換えません。
モデル・全ログはGit除外の`runs/phase3c/`、統計・対応差・比較図は`artifacts/phase3c/`です。
繰り返し利用した検証セットの探索的な結果であり、未使用最終セットでの一般化確認とは区別します。
追加診断では新しい50kモデルの同じ検証プレイを再現し、2048を作れる合法手を見送った回数を調べます。
主比較に含めない事後的な観測で、行動の上書きや学習の追加は行いません。

全10シード・各条件50k、非ゼロλの本学習計1,000,000ゲームを完了しました。

| 50k条件 | 平均得点 | 中央値 | 1024到達率 | 2048達成率 |
| --- | ---: | ---: | ---: | ---: |
| TD(0)（既存） | 20049.46 | 20972 | 91.40% | 33.95% |
| λ=0.5、H=32 | 20046.26 | 20478 | 94.05% | 25.45% |
| λ=0.8、H=32 | 16003.28 | 16034 | 90.80% | 21.95% |

**両候補とも改善を確認できず、判定Bです。全10シードでTD(0)より達成率が低下しました。**
率差はλ=0.5が−8.50、λ=0.8が−12.00ポイント。
2比較を調整したseed単位t区間（各97.5%）は[−12.76, −4.24] / [−15.30, −8.70]、
共通ゲーム差も含む調整後bootstrapは[−14.15, −2.70] / [−17.15, −6.85]ポイントでした。
この結論は今回の固定条件と検証セットに限り、通常の無限履歴TD(λ)全体を否定するものではありません。

学習合計3,234.39秒（約53.9分）、保存・検証込み3,269.30秒、最大観測RSS115.42MiBでした。
数値の非有限化・異常中断・本学習と新checkpoint検証の打ち切りはいずれも0でした。
**283テスト・ruff check / format成功**、旧877成果物の不変、
別プロセスの66保存状態と新モデル12,000検証ゲームの一致を確認しました。

事後診断ではλ=0.5の174/2000ゲームで、2048を作れる合法手を見送った後に失敗しました。
目的関数と価値推定誤差の寄与は未分離ですが、次はTD(0)を基準に、
2048達成を明示する報酬設計を単独要因で検証することを提案します。今回は報酬・行動を変更していません。

全seedの表・近似の限界・資源測定・追加診断は[Phase 3C報告](docs/phase3c-report.md)、
[統計要約](artifacts/phase3c/study-summary.json)、[対応差](artifacts/phase3c/paired-differences.json)、
[再現照合](artifacts/phase3c/verification.json)、[事後診断](artifacts/phase3c/objective-diagnostics.json)にあります。

![TD(λ)の学習曲線](artifacts/phase3c/learning-curves.png)

## Phase 3D: 初回2048達成ボーナス4096

基準は`5c8f162`です。旧ゲーム・TD(0)・TD(λ)・DQN・観戦の既定モデルを保持し、
独立パッケージ`learning_2048_phase3d`でA=合体得点のみ、B=合体得点＋初回2048ボーナス4096を比較します。
17パターン・α0.1・γ1・greedyと完全同点の一様乱数・2000操作上限を固定します。
ボーナスは実際の合法合体で最初に2048以上を作ったときだけ付与し、元のゲーム得点へ加算しません。
詳しいQ式と更新位置は[報酬仕様](docs/phase3d-algorithm.md)にあります。

AはPhase 3A/Bの10シードの保存済み50kモデル、Bは同じ10シードでゼロから各50kです。
10k/25k/50kを記録し、主比較は50kの2048達成率1件、実用上の改善幅+5ポイントです。
**新規検証92000〜92499の500ゲーム**を学習前に固定し、A/B両方へ適用します。
最終評価セットは使用せず、旧最終データの内容は保護目的でも開かずファイル属性で確認します。
初期案の検証seedと単体テストの重複を修正した履歴は`runs/phase3d/`に保持しています。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
.\.venv\Scripts\python.exe scripts/experiment_phase3d.py register
.\.venv\Scripts\python.exe scripts/experiment_phase3d.py diagnose
.\.venv\Scripts\python.exe scripts/experiment_phase3d.py smoke
.\.venv\Scripts\python.exe scripts/experiment_phase3d.py first
.\.venv\Scripts\python.exe scripts/experiment_phase3d.py remaining
.\.venv\Scripts\python.exe scripts/experiment_phase3d.py baseline
.\.venv\Scripts\python.exe scripts/analyze_phase3d.py
.\.venv\Scripts\python.exe scripts/verify_phase3d.py
```

既定の本実験rootは**`runs/phase3d-main/`**です。既存の登録・診断・gate・分析結果は上書きしません。
再現実行は全段階へ`--root runs/新しい名前`、分析へ`--output artifacts/新しい名前`、
検証へ`--artifacts artifacts/新しい名前`を渡してください。A入力の旧50kモデルと対応JSONは先に必要です。
完了学習区間はスキップし、途中ログが残る区間の自動再学習は拒否します。
CPU単一スレッド、区間1200秒・RSS768MiB、非有限値・極端値で安全停止します。
初回シードの技術・資源検査後に残り9シードを実行し、得点によるゲートは設けません。

```python
from pathlib import Path
from learning_2048_phase3d.model import BonusTuple, load_policy

model = BonusTuple.load(Path("runs/phase3d-main/seed-1300000000/game-025000.npz"))
result = model.episode(91900, diagnostics=True)  # 推論のみ、外部報酬入力なし
print(result["score"], result["learning_reward"], result["bonus_reward"])
# 旧形式は load_policy(path) で元のクラスのまま読めます。
# 再開: model.episode(model.config.seed + model.games, learning=True)
```

再開はゲーム境界のみです。重み・報酬設定・ゲーム/更新数・得点と報酬の累積台帳を復元します。
推論は保存された報酬仕様でQを計算するため、追加の学習報酬・教師値入力は不要です。
ボーナスは有限で、勝利手を強制する規則ではありません。
今回の効果は、報酬を含むQの選択と重み学習を含む総合効果で、その寄与は個別には分離していません。
新モデルをブラウザの既定モデルへ自動反映せず、旧観戦ローダーとの新形式接続も本フェーズでは変更しません。

検証と事前診断は`diagnostics=True`で見送り・Vスケールを測定します。
学習ログの診断用欄は軽量化のため既定値0であり、学習中の見送りが実測0だったことを意味しません。
学習得点・報酬・ボーナス・初回1024時刻・TD誤差は学習中にも記録しています。
モデル・全ログはGit除外の`runs/phase3d-main/`、統計とグラフは`artifacts/phase3d/`へ保存します。

全10学習seed・各50kの比較が完了しました。新検証500ゲームを各モデルへ適用した結果です。

| 条件 | 平均ゲーム得点 | 中央値 | 2048達成率 |
| --- | ---: | ---: | ---: |
| A: 合体得点のみ | 20012.41 | 20952 | 32.86% |
| B: 初回4096ボーナス | 19491.52 | 20608 | 57.66% |

**達成率は+24.80ポイント、全10seedで改善しました。** 学習seed単位t95は[+22.71, +26.89]、
ゲームのみbootstrap95は[+22.90, +26.76]、両方を含むcrossed bootstrap95は[+21.68, +28.00]ポイントです。
両主要区間の下限が、事前の実用幅+5ポイントを上回りました。
一方、平均ゲーム得点は−520.90点（約−2.60%）でした。ゲーム得点へボーナスは含めていません。
1024到達後の成功率は35.90→62.67%、即時勝利機会の見送り率は89.36→73.60%でした。

学習合計1325.14秒（約22.1分）、評価・保存込み1367.92秒、最大観測RSS264.23MiB。
**309テスト・ruff成功**、全報酬台帳、34保存状態、B15,000/A5,000検証ケースの再現を確認しました。
旧成果物・観戦既定モデルを保持し、最終評価セットは未使用です。

効果は報酬込みQと学習重みを含む方策全体の差です。次はその2要因を追加学習なしの推論対照で分離する案を提案します。
新しい検証セットでも探索的な結果であり、最終評価の代替ではありません。
全seed・得点とのトレードオフ・履歴修正・再現手順は[Phase 3D報告](docs/phase3d-report.md)、
[統計要約](artifacts/phase3d/study-summary.json)、[対応差](artifacts/phase3d/paired-differences.json)、
[再現照合](artifacts/phase3d/verification.json)にあります。

![初回2048ボーナスの学習曲線](artifacts/phase3d/learning-curves.png)

## Phase 3E: 学習済み重みと推論ボーナスの2×2比較

基準は`81cdc78`です。既存10seed・50kのA/B重みを保存したまま、推論専用の読み取り専用コピーで
A0/A1/B0/B1を評価します。A/Bは学習条件、0/1は推論ボーナス0/4096です。
ゲーム、重み、元の学習設定、観戦既定モデルは変更しません。
[既存実装の監査](docs/phase3e-audit.md)では、Phase 3Dのボーナスが選択QとTDバックアップの両方に
使われる設計と実装の一致を確認しました。

新しい`InferencePolicy`に学習・保存機能はなく、カーネルにもTD更新分岐がありません。
元の学習設定を変更せず、独立した`inference_bonus`だけを指定します。

```python
from pathlib import Path
from learning_2048_phase3d.model import load_policy
from learning_2048_phase3e.inference import InferencePolicy

source = load_policy(Path("runs/phase3d-main/seed-1300000000/game-050000.npz"))
policy = InferencePolicy.from_model(source, inference_bonus=0)  # B0
result = policy.episode(91900)  # 推論のみ。learning引数は受け付けません。
print(result["score"], result["won"])
```

[固定計画](configs/phase3e-plan.json)はPhase 3Dと同じ92000〜92499の500ゲーム、4条件×10seedです。
共通seedでも、各方策が使う乱数のprefix長・空マスの対応・遷移系列は異なります。
4つの主な率差に対して、学習seedを独立単位とするt95、ゲームのみ・crossed bootstrap95、
4比較Bonferroni区間（各98.75%）を保存します。
モデル選択・ハイパーパラメーター調整・最終評価は行いません。

```powershell
.\.venv\Scripts\python.exe scripts/experiment_phase3e.py register
.\.venv\Scripts\python.exe scripts/experiment_phase3e.py run
.\.venv\Scripts\python.exe scripts/analyze_phase3e.py
.\.venv\Scripts\python.exe scripts/verify_phase3e.py
```

入力は既存A50k（Phase 3A/B）とB50k（Phase 3D）の20モデルとPhase 3Dの検証記録です。
出力は`runs/phase3e/`、集計・グラフは`artifacts/phase3e/`です。既存先への登録・分析は上書きしません。
完了セルの再実行はハッシュ確認後スキップし、未完了ログは保存して停止します。
再現時は全段階へ`--root runs/新しい名前`、分析へ`--output artifacts/新しい名前`、
検証へ`--artifacts artifacts/新しい名前`を指定してください。
CPU単一スレッド、各500件ブロック300秒・RSS768MiBを上限とします。

| 条件 | 2048達成率 | 平均ゲーム得点 |
| --- | ---: | ---: |
| A0 | 32.86% | 20012.41 |
| A1 | 53.50% | 19781.74 |
| B0 | 46.18% | 19635.21 |
| B1 | **57.66%** | 19491.52 |

推論ボーナスだけの効果A1−A0は**+20.64ポイント**、B1−B0は+11.48、
推論ボーナスなしの学習条件差B0−A0は+13.32、交互作用は**−9.16ポイント**でした。
4比較調整後も①〜③は正、④は負の区間でした。単純加算の相乗効果は確認されませんでした。
Phase 3Dの総差は20.64＋13.32−9.16＝24.80ポイントと分解できます。
この等式を、互いに独立した因果寄与率とは解釈しません。

最高の点推定B1でもゲーム得点はA0より520.90点低く、達成率と得点にはトレードオフがあります。
学習条件差には行動選択・経験分布の差が残るため、次は同一経験列を使った対照学習を提案します。
今回は**研究用追加学習0、モデル・設定変更0**、A0/B1の保存結果と全操作列10,000件が一致しました。
**327テスト・ruff成功**、別プロセスの全20,000ケース再現、元20モデルの不変を確認しました。
詳細な区間、全seed、推論速度、限界は[Phase 3E報告](docs/phase3e-report.md)、
[統計要約](artifacts/phase3e/study-summary.json)、[対応差](artifacts/phase3e/paired-differences.json)、
[検証](artifacts/phase3e/verification.json)にあります。

![学習重みと推論ボーナスの比較](artifacts/phase3e/factorial-comparison.png)

## Phase 3F: 固定経験によるTD更新報酬の寄与

基準は`d9e254f`です。[実装前の計画](configs/phase3f-plan.json)と
[アルゴリズム仕様](docs/phase3f-algorithm.md)を固定し、既存20モデルを読み取り専用の教師に使います。
各ゲームで教師A0/B1を独立に確率0.5で選び、ゲームが終わるまで同じ教師を使います。
経験は1ゲームずつ生成してからU/Bへ同じ順序で渡し、学習器の値や行動は収集に使いません。

| 学習条件 | TD更新報酬 | 初期重み | 次状態のバックアップ |
| --- | --- | --- | --- |
| U | 合体得点 | 0 | 固定教師の実際の次行動 |
| B | 合体得点＋初回2048ボーナス4096 | Uと同じ0 | Uと同じ次行動 |

これは固定教師方策のAfterstate TD(0)評価です。従来の自律TD(0)のmax Qバックアップと異なります。
現在の合体報酬を現在のAfterstateへ重複加算せず、**次行動の得点・ボーナスと次Afterstate価値**を
現在のAfterstateの目標に使います。終端の残余価値は0、時間上限は未実行の教師の次行動でブートストラップします。
ボーナス0で同じ目標を与えた更新が既存関数と一致することを確認し、既存TD(0)は変更しません。

入力にはA50k（Phase 3A/B）とB50k（Phase 3D）の20モデルが必要です。
新しい学習seedは2300000000〜2390000000（間隔10000000）、各50,000共有ゲームです。
U/B各々50万ゲーム分の更新を行いますが、生成する研究経験は共有50万ゲームです。
別の100ゲームの技術スモークでは50ゲーム時点で保存・復元して再開します。

```powershell
.\.venv\Scripts\python.exe scripts/experiment_phase3f.py register --root runs/phase3f-smoke
.\.venv\Scripts\python.exe scripts/experiment_phase3f.py smoke --root runs/phase3f-smoke
.\.venv\Scripts\python.exe scripts/experiment_phase3f.py register
.\.venv\Scripts\python.exe scripts/experiment_phase3f.py run
.\.venv\Scripts\python.exe scripts/analyze_phase3f.py
.\.venv\Scripts\python.exe scripts/verify_phase3f.py
```

登録と本実験は既存ログを上書きせず、既定の本実験rootは`runs/phase3f-main/`です。
再現実行はスモーク・本実験それぞれに別の`--root`、分析に`--output`、検証に`--root`・`--smoke`・
`--artifacts`を指定します。既存ファイルがあれば停止し、失敗ログは保持します。
全モデル・大容量のゲームログはGit除外です。最初のゲームは全遷移を保存し、他はseed・教師・遷移SHAと
学習器ごとの同一入力ハッシュ鎖を保存します。固定教師とseedから経験を再生成できます。

10k/25k/50kでU/Bを別名保存します。モデルと共同checkpointには元教師の識別、学習設定、重み、
ゲーム/更新数、得点・報酬台帳、入力ハッシュ鎖を保持します。再開はゲーム境界のみです。

```python
from pathlib import Path
from learning_2048_phase3f.model import FixedTuple
from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase3f.experiment import train_seed, verify

root = Path("runs/phase3f-main")
source = FixedTuple.load(root / "seed-2300000000/B-game-050000.npz")
policy = InferencePolicy.from_model(source, inference_bonus=0)  # B0、更新しない
print(policy.episode(93500)["score"])

# 中断後、25kのU/Bがそろい、それ以降の出力がまだ存在しない場合:
# verify(root)
# train_seed(root, 2300000000, resume=25000, target=50000)
```

checkpointより後の完了ログや部分ログがある場合も削除せず、別の登録先へcheckpointと必要な以前の
記録をコピーして再開してください。`run`は完了シードを自動で飛ばすコマンドではありません。
同一実行環境の重み・台帳・入力列のビット一致を検証し、異なるCPU/Numbaでの浮動小数点一致は保証しません。

CPU単一スレッド、1,000ゲーム区間300秒・RSS768MiB、非有限値・極端なTD誤差/重みで停止します。
独立の新検証93000〜93499を50kのU0/U1/B0/B1へ共通適用します。
10学習seedを独立単位に対応差とt95、ゲームのみ/crossed bootstrap95、4比較調整98.75区間を算出します。
見送り率は各方策が訪問した盤面の機会数を分母にするため、盤面集合の違いを含みます。
同じ評価seedでも方策によって実際の遷移や使用乱数のprefixは異なります。
過去の最終評価セット、モデル選択、追加のパラメーター探索、観戦既定モデルの変更は行いません。

10学習seed・各50,000共有ゲームが完了し、共通の新検証500ゲームで次の結果を得ました。

| 条件 | 更新ボーナス | 推論ボーナス | 2048達成率 | 平均ゲーム得点 |
| --- | ---: | ---: | ---: | ---: |
| U0 | 0 | 0 | 25.28% | 19,009.31 |
| U1 | 0 | 4096 | 41.32% | 18,882.69 |
| B0 | 4096 | 0 | 47.70% | 19,449.33 |
| B1 | 4096 | 4096 | **54.70%** | 19,369.13 |

同じ経験・推論条件での更新報酬差は、B0−U0が**+22.42ポイント**、B1−U1が**+13.38ポイント**でした。
学習seed単位の95%信頼区間はそれぞれ[+19.39, +25.45]、[+9.48, +17.28]ポイントで、
両比較とも10/10 seedで正でした。推論ボーナス差U1−U0は+16.04、B1−B0は+7.00ポイントです。
4比較の調整後区間とゲームseed由来の不確実性も[Phase 3F報告](docs/phase3f-report.md)に記載しています。

この効果は固定教師が作る経験分布に条件付けた結果です。Phase 3Eは自律学習・max Qバックアップ・
別の検証seedを使うため、絶対性能差を報酬更新だけに帰属させることはできません。
50万共有ゲーム・各学習器527,324,967更新で入力ハッシュ鎖が一致し、**346テスト・ruff・wheelビルド成功**、
保存状態60件と評価20,000件の別プロセス再現を確認しました。
[統計要約](artifacts/phase3f/study-summary.json)、[対応差](artifacts/phase3f/paired-differences.json)、
[再現検証](artifacts/phase3f/verification.json)を保存しています。

![固定経験下の達成率と得点](artifacts/phase3f/factorial-comparison.png)

## Phase 3G: 教師混合率と報酬更新効果

基準は`2e545c7`です。[事前固定計画](configs/phase3g-plan.json)と
[実験仕様](docs/phase3g-protocol.md)に従い、Phase 3Fの教師と学習seedの対応、初期重み、
17パターン、学習率、報酬以外のTD更新、乱数系列、50,000ゲームを維持します。
新規p=0はA0教師のみ、p=1はB1教師のみです。p=0.5は旧Phase 3Fの保存済みモデルを利用し、再学習しません。
各pで同じ経験を通常報酬Uとボーナス報酬Bに与え、それぞれ推論ボーナス0/4096で評価します。

空きマス数の分布は**操作前の盤面を1操作につき1件**集計します。長いゲームは多くの盤面を寄与します。
最大タイルは各ゲームの最終盤面を1件として集計します。
旧p=0.5では50万ゲームを保存済み教師とseedから再生し、全経験SHAと両学習器の入力ハッシュ鎖を
旧ログと照合してから空きマス分布を算出します。この再生に重み更新はありません。

新しい検証seed 94000〜94499を3混合率・10学習seed・4条件のすべてに使用します。
各混合率のB0−U0、B1−U1の6件と、両推論条件それぞれのp=1とp=0の効果差2件を事前固定し、
通常95%区間と8比較Bonferroni調整後の99.375%区間を報告します。
学習seed単位の区間と、ゲームseedのみ・学習seedとゲームseed両方のbootstrapを分けます。
教師によってゲーム長や更新回数が変化するため、混合率間の絶対性能差には経験分布と更新回数の差が含まれます。

```powershell
.\.venv\Scripts\python.exe scripts/experiment_phase3g.py register
.\.venv\Scripts\python.exe scripts/experiment_phase3g.py smoke
.\.venv\Scripts\python.exe scripts/experiment_phase3g.py train
.\.venv\Scripts\python.exe scripts/experiment_phase3g.py replay
.\.venv\Scripts\python.exe scripts/experiment_phase3g.py evaluate
.\.venv\Scripts\python.exe scripts/analyze_phase3g.py
.\.venv\Scripts\python.exe scripts/diagnose_phase3g.py
.\.venv\Scripts\python.exe scripts/verify_phase3g.py
```

既定rootは`runs/phase3g/`です。`train`と`replay`は別ディレクトリを使うため、各1スレッド・計2プロセスまで
並行実行できます。上記の順に1プロセスずつ実行しても結果は同じです。
出力先への上書きは拒否します。再実行は`--root`、分析には`--output`、検証には`--artifacts`を指定します。
入力にはPhase 3Fの保存済みモデル・経験ログと、その元の20教師モデルが必要です。

ゲーム境界の保存状態から再開する場合は、両学習器のcheckpointがそろい、その後の出力がまだないことを確認して
`learning_2048_phase3g.experiment.train_seed(root, mix, seed, resume=25000, target=50000)`を使用します。
後続の完了ログや部分ログがある場合は保持し、別の登録先へ必要なcheckpointと以前の記録をコピーして再開します。
`train`コマンドは完了シードを自動でスキップしません。技術スモークは各新条件の先頭100ゲームを利用し、
新規学習の100万共有ゲームに含めます。

10学習seedの評価が完了しました。下表は同一p・同一推論条件における更新報酬差B−Uです。

| B1教師の確率 | 推論ボーナス0 | 推論ボーナス4096 |
| ---: | ---: | ---: |
| 0 | +15.92ポイント | +3.42ポイント |
| 0.5 | +21.36ポイント | +12.76ポイント |
| 1 | +18.90ポイント | +18.02ポイント |

推論0では3条件とも8比較調整後の学習seed区間・crossed区間が正でした。
推論4096のp=0はseed t95が[−0.48, +7.32]ポイントで0を含み、改善を確認できませんでした。
推論4096でのp=1とp=0の効果差は+14.60ポイント、seed t95は[+7.23, +21.97]、
8比較調整後は[+3.05, +26.15]でした。推論0の端点差は+2.98で、調整後区間が0を含みました。
混合率間では経験分布に加えてゲーム長・更新数・2048報酬の発生数も変わるため、その単独原因は未確定です。

新規100万共有ゲームと、更新を行わない旧50万ゲームの診断再生を完了しました。
旧再生の経験SHA・入力鎖を全件照合し、**361テスト・ruff・wheelビルド成功**。
結果、教師別の経験分布、各seed、再現性と最終評価計画は[Phase 3G報告](docs/phase3g-report.md)、
[統計要約](artifacts/phase3g/study-summary.json)、[対応差](artifacts/phase3g/paired-differences.json)、
[再現検証](artifacts/phase3g/verification.json)にあります。

![教師構成と更新報酬効果](artifacts/phase3g/teacher-mixtures.png)

## Phase 4: 事前登録と最終評価

[事前登録書](docs/phase4-preregistration.md)と[機械可読登録](configs/phase4-preregistration.json)を
ローカルコミットし、作業ツリーがcleanであることを確認してから最終評価を実行します。
Aは自律学習・更新／推論ボーナス0、Bは自律学習・更新／推論ボーナス4096、
Cは固定教師p=0.5・更新／推論ボーナス4096です。各10保存モデルを再学習せずに使用します。

最終ゲームseedは5000000〜5000999の1,000個で、3条件へ共通に適用します。
主比較はB−A、副次比較はC−Bです。10組の学習seedを単位とした対応差、
ゲームseedのみと学習seed・ゲームseedの両方を再抽出した不確実性を区別します。
最終結果によるモデル再選択には別の独立検証が必要です。

```powershell
# 未実行状態で登録し、登録内容とコードをローカルコミットしてcleanを確認する。
.\.venv\Scripts\python.exe scripts/prepare_phase4.py
# コミット後に一度だけ実行。既存の出力がある場合は再実行を拒否する。
.\.venv\Scripts\python.exe scripts/experiment_phase4.py
.\.venv\Scripts\python.exe scripts/analyze_phase4.py
.\.venv\Scripts\python.exe scripts/verify_phase4.py
```

最終ログはGit除外の`runs/phase4-final/`へ保存し、再集計・検証でゲームを再実行しません。
欠損や例外があれば部分ログを残して停止し、同じ最終セットを勝手に再実行・再選定しません。

事前登録コミット`0149d94`をcleanの状態で確認後、最終評価を一度だけ実行しました。
各条件10モデル×1,000ゲームの結果は、A **31.95%**、B **58.30%**、C **53.73%**でした。
主比較B−Aは**+26.35ポイント**、学習seed t95は[+23.74, +28.96]、
学習seed・ゲームseedのcrossed bootstrap95は[+23.50, +29.23]です。
どちらの下限も事前登録した実用目標+5ポイントを超えました。

副比較C−Bは−4.57ポイントで、2比較調整後の学習seed t97.5は[−7.84, −1.30]、
crossed97.5は[−7.83, −1.15]でした。Cの経験にはB教師が含まれるため、教師組で対応付けた比較です。
Bの平均ゲーム得点はAより466.64点低く、達成率の改善と得点低下が今回も観測されました。
結果でモデルを選び直す場合には、別の独立したゲームデータによる確認が必要です。

最終ログから再集計し、最終ゲームを再実行せずに30,000件と30モデルを検証しました。
不正操作・打ち切り・例外は0、全373テスト・ruff・wheelビルドが成功しました。
生ログとゲーム単位の対応差はGit除外です。各モデル、区間、過去の検証との比較と制約は
[Phase 4報告](docs/phase4-report.md)、[集約統計](artifacts/phase4/study-summary.json)、
[再集計検証](artifacts/phase4/verification.json)にあります。

## Phase 5：99面同時観戦

Phase 4のモデルを更新せず、Python環境で最大99ゲームを独立に進め、1つのChromium画面で観戦できます。Phase 2の `watch-2048` は従来どおり使えます。プロジェクトルートから次を実行してください。

```powershell
.\.venv\Scripts\python.exe -m learning_2048_arena.cli
# 比較モードで起動する場合
.\.venv\Scripts\python.exe -m learning_2048_arena.cli --mode versus
```

Chromiumが未導入の場合は、Phase 2と同じプロジェクト専用のブラウザを準備します。

```powershell
$env:PLAYWRIGHT_BROWSERS_PATH = "$PWD\.tools\playwright"
.\.venv\Scripts\python.exe -m playwright install chromium
```

`チャレンジ` は同一モデル99面、`新旧AI対抗戦` はA/B/C各33面、`対応seed対抗戦` は各組のA/B/Cに共通seedを使います。画面でモードやモデルを変更した後、**一斉スタート**を押して盤面を作り直し、**再生**を押します。1手進めるは一時停止中の全プレイ中盤面をそれぞれ1手進めます。盤面クリックで拡大し、合法手ごとの合体得点・Afterstate価値・初回達成ボーナス・合計値を確認できます。合計値と選択は既存の推論カーネルによります。2048達成時の価値は既存の終了仕様に従って0です。2000手上限の打ち切りは敗北と区別して表示します。各モデルの達成率は、終了・打ち切り済みの盤面を分母とした途中経過です。

各ファミリーは最終評価結果によらず、Phase 4登録順の先頭の学習シードを固定採用します。ゲームseedは既存実験と離れた範囲から生成し、通常モードでは盤面ごとに独立です。対応seedモードでは同一組の3ファミリーだけが共有します。観戦結果は独立した最終評価ではありません。学習やモデル更新は行いません。

終了盤面の履歴は既定で `runs/phase5/history/` に保存され、リプレイ画面から再生できます。途中の選択盤面も手動保存できます。履歴は最大198件、1ゲーム2001フレームに制限し、上限時は旧履歴を削除せず新規保存を停止します。seed台帳と履歴はGit対象外です。停止ボタン、ブラウザを閉じる操作、またはCtrl+Cでサーバーとブラウザを終了します。`--count 1` などで1〜99面に減らせます。性能検証を新規seedで再実行する場合は `.\.venv\Scripts\python.exe -m scripts.verify_phase5` を使用します。結果は別名の `runs/phase5-verification/` 内に作成し、掲載済みの結果を上書きしません。

[Phase 5報告](docs/phase5-report.md)・[99面の実画面](artifacts/phase5/arena-99.png)・[性能計測](artifacts/phase5/benchmark.json)も参照してください。

### Phase 5.1：オートピックアップとテーマ

拡大盤面の **AUTO PICK** をONにすると、3・5・10秒間隔で表示対象を切り替えます。直近8秒以内の未表示の2048達成、ゲームオーバーを優先し、その後は1024以上や高得点の進行中盤面を候補にします。直近5盤面をできるだけ避けます。盤面を手動選択した後は10秒間「手動優先」と表示して自動切替を保留します。自動選択はゲームの一時停止中も表示を切り替えますが、リプレイ中と全盤面終了時は停止します。一斉スタートで履歴をリセットします。初期設定はOFFです。

右上の **THEME** でDark／Lightを変更できます。設定はブラウザのlocalStorageに保存し、次回も復元します。正しくない保存値やストレージを利用できない場合はDarkになります。観戦アプリは設定保持のため `runs/phase5/browser-profile/` に専用プロファイルを置き、既定の `http://127.0.0.1:18745` で起動します。同じポートまたはプロファイルを使う観戦画面は同時に起動できません。ポート競合時は `--port 18746` のように変更できますが、ブラウザの保存設定はポートごとに独立します。`--root` を変更した場合も別プロファイルになります。これらはPhase 2の観戦とは別です。

[Phase 5.1報告](docs/phase51-report.md)、[ライト画面](artifacts/phase51/arena-99-light.png)、[ダーク画面](artifacts/phase51/arena-99-dark.png)を参照してください。

### Phase 5.2：エンドレス観戦・自動ハイライト

`ENDLESS` をONにして全体再生すると、全盤面の終了後に新しい観戦seedで次周回を開始します。既定はOFFです。画面上部に現在の周回、終了済み試合数、2048達成数と達成率を表示します。達成率の分母には打ち切りも含みます。一斉スタートは現在の周回と累計をリセットしますが、保存済み履歴と観戦seed台帳は保持します。対抗戦の対応seedモードでは、同一組の3モデルだけがseedを共有します。

`ハイライト` は既定ONです。2048達成と1024到達後の敗北を検出し、直前15手までの盤面を拡大表示で再生します。ハイライト速度は0.25・0.5・1・2倍で、1倍は1手0.5秒です。全体再生・一時停止・1手送りとは独立し、ハイライト自身の停止・再生とスキップも使えます。周回終了時は待ち行列と再生中のハイライトが終わるまで次周回を待ちます。手動選択と保存済みリプレイを優先し、Auto Pickよりハイライトを優先します。手動選択後は10秒待って自動表示を再開します。手動選択で表示中のハイライトを中断した場合はそのハイライトを終了扱いにします。ハイライトをOFFにするか一斉スタートすると、一時待ち行列は破棄されます。

一時ハイライトは最大16件、各16盤面で、満杯時は優先度の低い候補を省略します。省略件数は画面に表示します。既存の永続履歴198件上限はそのままで、満杯でも古い履歴は削除しません。seed台帳は重複回避のため観戦ゲームごとに小さな記録を追加します。長期間の運用ではディスク上の台帳が増えるため、既存台帳を消去せず容量を管理してください。

[Phase 5.2報告](docs/phase52-report.md)、[ライト画面](artifacts/phase52/endless-light.png)、[ダーク画面](artifacts/phase52/endless-dark.png)を参照してください。動作・性能確認を新しい観戦seedで再実行するには `.\.venv\Scripts\python.exe -m scripts.verify_phase52` を使用します。

## Phase 6：2048以降の継続と開発実験

99面観戦の「目標タイル」で2048／4096／8192／Endlessを選び、操作上限を選んで「一斉スタート」を押します。既定は従来どおり2048・2000手です。継続モードでも2048到達は記録し、目標達成・ゲームオーバー・操作上限を区別します。4096到達をハイライトし、2048／4096／8192の到達数を表示します。Endlessも選択した操作上限で打ち切ります。

「研究 C」は `runs/phase6-main/model-0/C/checkpoint-002000.npz` が存在し、識別情報が一致する場合に限り選択可能です。元の自律Bが既定です。研究モデルはGitに含まれず、別環境ではチェックポイントがなければ選択できません。モデル番号0を固定しており、最終評価結果による選択はしていません。

継続版は既存の17パターン・重みを利用するため、価値表の入力では2048以上を同じ値に写します。盤面、合体、得点、終了条件では4096以上を正確に区別します。この特徴の情報欠落は高タイル学習の重要な制約です。2048停止では従来の推論と同じ行動を再現し、継続時は到達後も価値を計算します。新しい開発・報告seedによる結果は正式な最終評価ではありません。

学習条件は [実験計画](configs/phase6-plan.json) に固定し、結果は [Phase 6報告](docs/phase6-report.md)、[集計](artifacts/phase6/summary.json)、[比較と学習記録](artifacts/phase6/analysis.json) に保存しました。[4096ハイライト実画面](artifacts/phase6/arena-4096-final.png)も参照できます。保存済み途中checkpointからの再開・完了済み検証は、プロジェクトルートで次を実行します。既存モデル・ログを上書きしません。

```powershell
$env:NUMBA_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m scripts.experiment_phase6
```

途中でエラーが起きた場合はログと部分出力を残して停止します。再開時は計画・元モデルのハッシュ、チェックポイントの設定・重み・次seedを検査します。チェックポイントはゲーム終了時点なので、ゲーム途中の中断分は次回に同じseedから再実行し、その重複実行も資源上限に計上します。

保存済み結果の照合には `python -m scripts.analyze_phase6` と `python -m scripts.analyze_phase6_game_seeds` を使います。前者はPhase 6報告用seedの基準モデルを診断目的で再生し、記録済みの結果と照合します。Phase 4最終評価seedは使用しません。

## Phase 6.1：高タイル特徴V2

V2は従来の17パターンを維持し、各特徴を基数16に拡張します。1024・2048・4096・8192・16384を区別し、32768以上は同じ値に飽和します。移行時はV2の各インデックスの桁を旧表現の上限11へ写し、対応する旧重みをコピーするため、移行直後は高タイルを含む盤面でも旧表現と同じ価値・行動になります。保存形式は `phase61-feature-v2` として区別し、旧形式へ誤って読み込めません。

99面観戦では、checkpointが存在するとモデル「研究 V1」「研究 V2」を選べます。モデル番号0を固定し、自律Bは既定のままです。研究モデルはGit対象外で、未保存の環境ではV2を選べません。目標16384、8192／16384の到達数と高タイル表示にも対応しています。

実験条件と上限は [計画](configs/phase61-plan.json) に固定し、結果は [Phase 6.1報告](docs/phase61-report.md)、[集計](artifacts/phase61/summary.json)、[比較分析](artifacts/phase61/analysis-v2.json) に保存しました。[V2での4096ハイライト](artifacts/phase61/arena-v2-4096.png)は観戦seedによる例で、正式な最終評価ではありません。

保存済みcheckpointからの再開、または完了済み実験の検証は、プロジェクトルートで次を実行します。既存のログ・モデル・結果は上書きしません。学習結果の再集計には `python -m scripts.analyze_phase61` を使います。

```powershell
.\.venv\Scripts\python.exe -m scripts.experiment_phase61
```

## Phase 6.2??????????

??????????4096?????????V1/V2???2?2???????????????seed??4096???? A 8.7%?B 6.2%?C 8.9%?D 5.7%??????????????????????????????8192????????????????????[Phase 6.2??](docs/phase62-report.md)???????[????](configs/phase62-plan.json)?[??](artifacts/phase62/analysis.json)???????????????????????Git??????

?????????????checkpoint???????????????????????????????????????????????????????????checkpoint????????

```powershell
.\.venv\Scripts\python.exe -m scripts.collect_phase62
.\.venv\Scripts\python.exe -m scripts.experiment_phase62
.\.venv\Scripts\python.exe -m scripts.analyze_phase62
```

## Phase 6.3????????????

????????4096????????????????????10%?25%?????????????????????????????????????????????Phase 6.2????????????4096???????????????????4096??????????????????????[Phase 6.3??](docs/phase63-report.md)?[??](artifacts/phase63/analysis-registered.json)?????????????????????Git??????

???????????????????????????????????checkpoint??????????????????????????

```powershell
.\.venv\Scripts\python.exe -m scripts.diagnose_phase63
.\.venv\Scripts\python.exe -m scripts.experiment_phase63
.\.venv\Scripts\python.exe -m scripts.analyze_phase63
.\.venv\Scripts\python.exe -m scripts.analyze_phase63 --three
```

## Phase 6.4?Expectimax???

????V2??????????????????????2??????????????????4096??????6.6%??2?45.2%?????8192?2??500????3??????????????????????????????????[Phase 6.4??](docs/phase64-report.md)??????????

99????????????????? V2????????????Expectimax 2????????????????????????????????Phase 6.3?5?????????????V2?????????????????????????????????????????????lock???????????????????

```powershell
.\.venv\Scripts\python.exe -m scripts.experiment_phase64
.\.venv\Scripts\python.exe -m scripts.analyze_phase64
```

## Phase 6.5?Expectimax?????

??????????????????????1,000???seed?5????1??2???10,000???????????4096????1?8.60%?2?48.08%?8192?????0/5,000?35/5,000????8192??35??34??4,000???????????????????????????????????[Phase 6.5??](docs/phase65-report.md)??????[????](docs/phase65-preregistration.md)??????[????](docs/phase65-next-research.md)??????????????Git??????

?????????????????????????????????

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_phase65
```

## Phase 6.6?Expectimax????

2?Expectimax????????????????????????????????????4096???48.74%??????0/5,000??????????????????????????8192?????????????????????????8,000????????????????????????[Phase 6.6??](docs/phase66-report.md)????????????????????????Git??????

????????????????????????????????seed??????????????seed?????????

```powershell
.\.venv\Scripts\python.exe -m learning_2048_phase66.inference runs/phase66-main/students/model-0/student.npz --seed 77000000000200
.\.venv\Scripts\python.exe -m scripts.verify_phase66
.\.venv\Scripts\python.exe -m scripts.analyze_phase66
```

## Phase 6.7: DAgger diagnosis

The registered five-model study compares the original student, a DAgger
student, an untrained student, and the one-step and two-step teachers on 200
new shared development seeds per model. DAgger improved mean score and
teacher agreement descriptively, but neither student reached 2048 in 1,000
games. These are development results, not a new final evaluation. See the
[study report](docs/phase67-report.md) and
[preregistration](docs/phase67-preregistration.md).

Verify the protected inputs and recompute the saved analysis without replaying
games:

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_phase67
.\.venv\Scripts\python.exe -m scripts.analyze_phase67
```

## Phase 6.8: N-Tuple residual distillation

The fixed-budget development experiment compared teacher and fixed-policy
mixture data with ordinary and gap-weighted classification losses. All four
residual conditions underperformed the original one-step model on 2048 and
4096 reach. The default arena model remains unchanged. See the
[Phase 6.8 report](docs/phase68-report.md) and
[preregistration](docs/phase68-preregistration.md).

Verify artifacts and reproduce saved analysis without replaying games:

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_phase68
.\.venv\Scripts\python.exe -m scripts.analyze_phase68_portable
```

## Phase 6.9: residual failure diagnosis

Frozen-model analysis reproduced the earlier fixed-position Q regret and found
that residual corrections frequently reverse correct one-step choices. CE
decreased even where teacher regret increased. Shrinking frozen residuals
reduced the observed fixed-position harm, but does not establish game
performance or select an alpha. No new training or game evaluation was run.
See the [Phase 6.9 report](docs/phase69-report.md),
[summary](artifacts/phase69/summary.json), and
[representative positions](artifacts/phase69/examples.json).

## Phase 6.10: bounded residual policy

With matched new training data, a smooth +/-100-point residual bound reduced
decision degradation and improved 2048 reach over an unbounded residual, but
remained below the original one-step policy. The arena default is unchanged.
See the [Phase 6.10 report](docs/phase610-report.md),
[preregistration](docs/phase610-preregistration.md), and
[analysis](artifacts/phase610/analysis.json).

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_phase610
.\.venv\Scripts\python.exe -m scripts.verify_phase610
```

## Phase 6.11: exact and selective Expectimax

An optimized two-ply search matched the reference actions on 10,000 saved
positions and all 1,000 paired development games, with lower measured per-move
time. Selective three-ply showed an uncertain 4096 improvement at substantially
higher cost; the 99-board UI and default model remain unchanged. The old Phase
6.8 verifier now checks the frozen manifests and permits only the explicitly
known later package addition. See the [Phase 6.11 report](docs/phase611-report.md)
and [registration](docs/phase611-preregistration.md).

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_phase611
.\.venv\Scripts\python.exe -m scripts.verify_phase611
.\.venv\Scripts\python.exe -m scripts.verify_phase68
```

## Phase 6.12: fast arena and independent confirmation

The 99-board arena now offers an optional fast two-ply research V2 mode; its
default and original reference two-ply remain unchanged. On 1,000 new shared
game seeds per model, selective three-ply increased observed 4096 reach from
47.82% to 49.88%, but the model-level interval included zero and the registered
decision was HOLD. See the [Phase 6.12 report](docs/phase612-report.md) and
[preregistration](docs/phase612-preregistration.md).

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_phase612_portable
.\.venv\Scripts\python.exe -m scripts.verify_phase612
```

## Phase 6.13: long-play evaluation (interrupted)

The preregistered 12,000-move evaluation stopped after 368 of 5,000 games when
Windows denied a checkpoint replacement. Both checkpoint files and the ledger
are preserved; do not restart or overwrite them without an integrity and budget
audit. Partial matched-seed results, the recovery constraints and the exact
failure are documented in the [Phase 6.13 report](docs/phase613-report.md) and
[preregistration](docs/phase613-preregistration.md).

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_phase613
.\.venv\Scripts\python.exe -m scripts.verify_phase613 --allow-partial
```

## Phase 6.13R: recovery and completed long-play evaluation

The interrupted evaluation was resumed from its verified 2,000-move state
using immutable checkpoints, and all 5,000 games are complete. The original
files and partial report remain preserved. See the [recovery report](docs/phase613r-report.md)
and [recovery plan](docs/phase613r-recovery-plan.md). The original runner must
still not be used against the preserved checkpoint files.

## Phase 6.14: paired search after 4096

On 973 new 4096 checkpoints, 8192 was reached by 20 two-ply and 30 selective
three-ply continuations. The exploratory paired interval includes zero, so the
effect remains uncertain and the default policy is unchanged. See the
[report](docs/phase614-report.md) and [preregistration](docs/phase614-preregistration.md).

## Phase 6.15: planning the next comparison

Saved paired outcomes and conditional power simulations suggest that the small
observed 8192 difference is difficult to confirm reliably with five models.
The selective three-ply option remains on hold; see the [planning report](docs/phase615-report.md)
for the assumptions, model and seed uncertainty, and projected costs.

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_phase615
.\.venv\Scripts\python.exe -m scripts.summarize_phase615
```

## Phase 6.16: two-stage inference and TD audit

An isolated two-stage V2 inference policy switches weights only when the
observed game reaches 4096. Initial weights matched the existing two-ply policy
in 10,000 synthetic boards and five technical games. The existing TD(0) target
is one-ply greedy and differs from the requested two-ply behavior; full training
and evaluation were therefore stopped at the requested gate. See the
[Phase 6.16 report](docs/phase616-report.md).

## Phase 6.16R: on-policy Stage 2

The selected two-ply next action is now supported by an isolated SARSA-style
afterstate TD implementation. In the preregistered exploratory comparison,
8192 after 4096 was reached by 19/982 frozen-baseline and 6/982 learned-Stage-2
games. The result did not improve performance; existing defaults remain intact.
See the [report](docs/phase616r-report.md), [update specification](docs/phase616r-update-spec.md)
and [preregistration](docs/phase616r-preregistration.md).

## Phase 6.17: Stage 2 diagnosis

Recorded Phase 6.16R actions were replayed without generating new games. On
the same 4096-arrival boards, the frozen and learned values selected different
actions in 222 of 982 cases; the paired 8192 outcomes were 19 baseline-only
and 6 learned-only successes. These exploratory observations do not establish
why the learning degraded performance. The [diagnostic report](docs/phase617-report.md)
describes the TD audit, uncertainty, reproducible outputs, and one proposed
conservative comparison. The default policy remains unchanged.

## Phase 6.18: frozen value blending

An exploratory, preregistered 2,000-game comparison mixed the frozen Stage 1
and Stage 2 values only after actual 4096. Conditional 8192 counts were
18/997, 20/997, 26/997 and 10/997 at Stage 2 proportions 0, 0.10, 0.25 and
1.00. Adjusted intervals for all three comparisons include zero; there is no
confirmed improvement. See the [Phase 6.18 report](docs/phase618-report.md)
and [preregistration](docs/phase618-preregistration.md). The arena default and
saved weights are unchanged.

## Phase 6.19: blend replication power gate

The saved 997 Phase 6.18 paired outcomes were analyzed before any new games.
The planned 5,000-game replication fits the approximate time and storage
budget, but its ability to resolve a +0.8-point effect is poor under both the
fixed-five-model simulation and an optimistic independent-game approximation.
The replication is on hold and no new games were run. See the
[Phase 6.19 report](docs/phase619-report.md).

## Phase 7.3 — 2048 EVOLUTION ARENA ライブ学習

```powershell
.\.venv\Scripts\python.exe -B -m scripts.phase73_live --run-id local-live-01 --gap-ms 28
```

ブラウザで `http://127.0.0.1:18747` を開き、LIVEの「学習開始」を押します。
起動時に学習を開始する場合は `--autostart` を追加します。
32個体・20世代の技術試験用計画は `configs/phase73-pilot.json` です。
同じ計画で別の実行IDを使うと、同じseedで再現を試せます。新しい試験には別のseedを登録した `--plan` を使用します。

1・4・8面、観戦対象、画面更新頻度は学習とは独立です。ブラウザを閉じてもサービスは継続します。
一時停止・安全終了は実行中のゲームを保存した直後に反映されます。
同じ実行ID・計画・`--gap-ms` でサービスを起動すると、確定済みゲームを飛ばして再開できます。
Ctrl+Cはサービスを安全終了します。状態変更はlocalhostの画面から操作できます。

REPLAYでは確定した世代またはPhase 7.1を選べます。
記録は `runs/phase73/live/<run-id>/` に保存します。
Phase 7.2の読み取り専用サーバーは従来どおりポート18746で起動できます。
検証結果と制限は[Phase 7.3報告書](docs/phase73-report.md)を参照してください。

## Phase 7.4 — 同時進行と観戦速度

```powershell
.\.venv\Scripts\python.exe -B -m scripts.phase74_live --run-id local-sweep-01 --width 8 --speed 20
```

ブラウザで `http://127.0.0.1:18748` を開き、「学習開始」を押します。
`--width 1/4/8` は同時進行数、面数はブラウザで独立して切り替えます。
`--speed 0` は高速学習、2・5・10・20は観戦用の周回速度です。
UIの「進行速度」は学習進行、「画面更新」は画面の取得頻度を設定します。

既定計画は32個体・2世代の技術試験です。安全終了後は同じ実行ID・計画・同時進行数で
起動し直し、「学習開始」で続きから進みます。完了世代はREPLAYで観戦できます。
過去のPhase 7.3起動手順もそのまま利用できます。
[Phase 7.4報告書](docs/phase74-report.md)

## Phase 7.8 の500世代を観戦する

親runの第0〜99世代と継続runの第100〜499世代を読み取り専用でつなぎます。
以下をリポジトリ直下で実行し、[ローカルのEVOLUTION ARENA](http://127.0.0.1:18762/)を開きます。

```powershell
.\.venv\Scripts\python.exe -m scripts.phase78_view --run-id phase78-evolution-b-500g --port 18762
```

学習のリプレイは1・4・8面。創始系譜、成長曲線、歴代記録と1024以上の
到達ゲーム、新規独立共通seedによる6世代代表の比較を表示します。
起動には親runと継続runの保存データが必要です。[Phase 7.8 報告書](docs/phase78-report.md)

## Phase 7.9 の900世代を観戦する

Phase 7.6、7.8、7.9のアーカイブを読み取り専用でつなぎます。
リポジトリ直下で実行し、[ローカルのEVOLUTION ARENA](http://127.0.0.1:18763/)を開きます。

```powershell
.\.venv\Scripts\python.exe -m scripts.phase79_view --run-id phase79-evolution-b-900g --port 18763
```

学習ゲームを1・4・8面で再生し、世代、個体、親子関係、創始系譜、成長曲線を確認できます。
「歴代記録」から最高得点と1024以上の到達ゲームを、「独立評価」から保存済み代表個体の
共通seed比較を開けます。起動には3つのrunの保存データと集計結果が必要です。
[Phase 7.9 報告書](docs/phase79-report.md)

## Phase 7.10のAfterstate TDを観戦する

リポジトリ直下で起動し、[ローカルのEVOLUTION ARENA](http://127.0.0.1:18764/)を
開きます。Phase 7.10の照合済み記録を読み込みます。

```powershell
.\.venv\Scripts\python.exe -m scripts.phase710_view --port 18764
```

学習曲線、学習途中と最高記録、未学習・学習済みの1手、同じ重みでの1手・2手、
GAおよび第一世代の共通seedリプレイを確認できます。
[Phase 7.10 報告書](docs/phase710-report.md)

## Phase 7.11の学習規模比較を観戦する

リポジトリ直下で起動し、[ローカルのEVOLUTION ARENA](http://127.0.0.1:18765/)を
開きます。1,000・5,000ゲーム時点の1手・2手、固定GAと第一世代を共通seedで
1・2・4・8面に並べられます。

```powershell
.\.venv\Scripts\python.exe -m scripts.phase711_view --port 18765
```

「歴代記録」から2048・4096以上の到達ゲームを開けます。
[Phase 7.11 報告書](docs/phase711-report.md)
