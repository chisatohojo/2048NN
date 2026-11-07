# 2048攻略学習AI — Phase 0

Windows 11 / Python 3.12 / CPU向けの研究基盤です。原作2048に対応するゲーム環境、
一様ランダムエージェント、固定シード評価を実装しています。攻略パターンのハードコードや
強化学習アルゴリズムの実装はありません。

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
  training/         Phase 1用の空の名前空間
tests/              ルール・API・乱数・評価・原作比較
scripts/            専用環境の準備、ベースライン再現
third_party/2048/   固定した原作コード・ライセンス・由来
artifacts/baselines/ 小さな固定評価結果
docs/phase0-report.md 実施報告と変更ファイル一覧
```

次の課題は、学習用シードと今回の固定評価シードを分離し、学習ループ・モデル保存・
追加評価シードによる検証を実装することです。ルールを変更せずエージェントを差し替えます。
ブラウザ操作・他ゲームへの対応は後続フェーズとします。

`.venv/`、`.tools/`、キャッシュ、`models/`、`checkpoints/`、`logs/`、`runs/`、`data/`、
代表的なモデルファイルは`.gitignore`で除外します。
Phase 0はローカルGitコミットまでが対象です。リモートは設定せず、pushは別途承認後に行います。
