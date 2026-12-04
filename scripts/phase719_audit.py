"""Seal decoded optimizer bits, final quality, and the technical-only Phase report."""

import io
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from learning_2048.afterstate.game import unbinary
from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import Store, sha
from scripts.phase719_guard import BASE, ROOT, RUN, phase_elapsed, research_spent


def read(name):
    return json.loads((ROOT / f"{name}.json").read_bytes())


def state_bits():
    states = []
    for stage in ("old", "continuous", "split"):
        folder = RUN / "technical" / stage / "phase719-technical-local" / "checkpoints"
        records = list(Store(folder).iter_records())
        state = records[-1][1]["learner"]
        states.append(
            torch.load(
                io.BytesIO(unbinary(state["optimizer"])), map_location="cpu", weights_only=True
            )
        )
    checked = 0
    for candidate in states[1:]:
        assert states[0]["param_groups"] == candidate["param_groups"]
        assert states[0]["state"].keys() == candidate["state"].keys()
        for key, fields in states[0]["state"].items():
            assert fields.keys() == candidate["state"][key].keys()
            for field, left in fields.items():
                a, b = left.numpy(), candidate["state"][key][field].numpy()
                assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
                checked += 1
    write_json(
        ROOT / "adam-bits.json",
        {
            "bitwise": True,
            "tensor_comparisons": checked,
            "includes_signed_zero": True,
            "runs": ["old", "continuous", "split"],
            "serialization_container_ignored": True,
        },
    )


def changed_python():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).splitlines()

    return sorted(
        set(
            git("diff", "--name-only", BASE, "--", "*.py")
            + git("ls-files", "--others", "--exclude-standard", "--", "*.py")
        )
    )


def closing_quality():
    ruff = Path(sys.executable).with_name("ruff.exe")
    subprocess.run([ruff, "check", "."], check=True)
    paths = changed_python()
    subprocess.run([ruff, "format", "--check", *paths], check=True)
    quality = read("quality")
    wheel = Path(quality["wheel"])
    assert sha(wheel.read_bytes()) == quality["wheel_sha256"]
    with ZipFile(wheel) as built:
        for path in Path("src/learning_2048/afterstate").glob("*.py"):
            assert built.read(path.relative_to("src").as_posix()) == path.read_bytes()
    write_json(
        ROOT / "closing-quality-corrected.json",
        {
            "lint": True,
            "format": True,
            "wheel_still_matches_package": True,
            "source_sha256": {p: sha(Path(p).read_bytes()) for p in paths},
        },
    )


def median(rows, key, field):
    return float(np.median([r[key][field] for r in rows]))


def report(gate, technical, protected, resources):
    paired = read("paired-costs")
    baseline = read("profile-baseline")
    optimized = read("profile-optimized")
    tests = read("tests")
    quality = read("quality")
    yield "# Phase 7.19 局所特徴型ネットワークの等価高速化"
    yield ""
    yield "**技術検証は合格。固定予算ゲートはHOLDのため、正式実験は実施しなかった。**"
    yield f"基準 `{BASE}`、事前登録 `{technical['source']}`。"
    implementation_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    yield f"実装コミット `{implementation_commit}`。最終監査コミットは完了応答に記載する。"
    yield "正式学習0ゲーム、独立評価0ゲーム。学習量増加による攻略性能は未測定である。"
    yield ""
    yield "## 実装と固定条件"
    yield ""
    yield "高速化は明示的に選択する追加モジュールに限定した。旧実装、モデルの既定設定、"
    yield "17パターン、72→16共有層、272→64→1、18,705パラメータ、FP32、tanhを維持した。"
    yield "学習率、Adam、Huber、FIFO容量、バッチ128、更新16手、同期500更新、epsilon、"
    yield "探索深さ・全枝・出現確率、合法手・同点・終端処理、25ゲーム保存も変更していない。"
    yield ""
    yield "1. NumPy/Numba局所層は4つの行インデックスを先に求め、各出力をレジスタで加算する。"
    yield "   bias、位置0、1、2、3のFP32加算順序を維持し、fastmathは使用しない。"
    yield "2. Torch局所層は位置補正の整数インデックスを再利用する。gather、sum、tanh、"
    yield "   勾配計算は元の演算を維持し、補正バッファはstate_dictに保存しない。"
    yield ""
    yield "識別子は `phase719-ordered-local-v1`。実装のSHA-256をimplementation.jsonに保存した。"
    yield "旧モデルとcheckpointの学習状態スキーマは共通で、旧版との相互読込みを確認した。"
    yield "ネットワーク出力の永続キャッシュはなく、重み更新後の古い値は再利用しない。"
    yield ""
    yield "## プロファイリングと計測規則"
    yield ""
    yield "旧版の最初の計測を保存してから候補を実装した。Phase 7.18の技術24ゲームの保存盤面・"
    yield "初期/最終重みと、Phase 7.12の保存盤面から選んだ低タイル・2048タイル・空き0～1マスを含む"
    yield "各8局面を固定した。128盤面、64反復、3ラウンド。入力はprofile-inputs.jsonで固定した。"
    yield f"入力SHA-256: `{baseline['input_sha256']}`。"
    yield ""
    yield "エンコード、パターン抽出、Torch/Numba局所層、連結、全体層、単一/128盤面、"
    yield "Neural-1/2、TD目標、実際の勾配更新、配列割当・コピー、checkpoint保存を測定した。"
    yield "特徴連結はメモリを共有するreshapeであり、コピーを削減する対象ではなかった。"
    yield "保存は各ラウンド3反復、その他は64反復。TD更新は既存バッチと頻度に合わせた実更新。"
    yield ""
    yield "部品別プロファイル（単独走行、3ラウンドの中央値、μs/呼出し）は次のとおり。"
    yield "パターンID欄は両走行とも旧式の整数式を測る対照であり、短縮の因果推定には使わない。"
    yield ""
    yield "| 部品 | 旧 中央値/P95 μs | 新 中央値/P95 μs |"
    yield "|---|---:|---:|"
    for key, label in (
        ("encoding_128", "盤面エンコード128"),
        ("pattern_ids_128", "パターンID抽出128 対照"),
        ("local_torch_128", "Torch局所特徴128"),
        ("concatenation_128", "特徴連結128"),
        ("global_128", "全体評価層128"),
        ("allocate_128", "配列割当128"),
        ("copy_128", "盤面コピー128"),
        ("checkpoint", "checkpoint保存・readback・fsync"),
    ):
        values = []
        for profile in (baseline, optimized):
            center = median(profile["rounds"], key, "median_ns") / 1000
            p95 = median(profile["rounds"], key, "p95_ns") / 1000
            values.append(f"{center:.2f}/{p95:.2f}")
        yield f"| {label} | {values[0]} | {values[1]} |"
    yield ""
    yield (
        f"単独プロファイルのPython RSSは旧{baseline['rss_bytes'] / 1024**2:.2f} MiB、"
        f"新{optimized['rss_bytes'] / 1024**2:.2f} MiB。"
    )
    yield ""
    yield "単独プロファイルには、変更していない全体層やコピーの時間にも変動がある。"
    yield "因果的な短縮率として扱わず、交互に旧/新を測る対応計測を主に使った。"
    yield "以下の時間は3ラウンドの中央値の中央値。Neuralは16判断まとめた時間であり、"
    yield "16件のバッチP95を個別判断P95と解釈しない。全標本のP75/P95はJSONに保存した。"
    yield ""
    yield "| 処理 | 旧版 μs | 高速版 μs | ラウンド別 新/旧の範囲 |"
    yield "|---|---:|---:|---:|"
    for key, label in (
        ("local_numpy_128", "局所層128盤面"),
        ("value_1", "価値1盤面"),
        ("value_128", "価値128盤面"),
        ("neural1_16", "Neural-1 16判断"),
        ("neural2_16", "Neural-2 16判断"),
        ("td_target_128", "TD目標128件"),
        ("td_update_128", "TD勾配更新128件"),
    ):
        old = median([r["old"] for r in paired["rounds"]], key, "median_ns") / 1000
        new = median([r["optimized"] for r in paired["rounds"]], key, "median_ns") / 1000
        ratios = [r["ratios"][key] for r in paired["rounds"]]
        yield f"| {label} | {old:.2f} | {new:.2f} | {min(ratios):.3f}～{max(ratios):.3f} |"
    yield ""
    yield "局所層単体は約38～54%短縮したが、全判断・TD更新にはラウンド間の変動が残った。"
    yield "評価外挿は登録どおり最大比1.236646を使用し、遅化を1へ切り捨てなかった。"
    yield "低/高/密集局面の別計測はstratified-costs.jsonに保存し、主倍率を選び直していない。"
    yield "Phase 7.15方式と同じrank上限17の符号化では、同一探索内の葉重複は23～52%。"
    yield "重複排除はGEMMバッチ形状と勾配の追加検証を要するため今回の2候補に追加しなかった。"
    yield ""
    yield "## 数値・学習・再開の等価性"
    yield ""
    yield "3種類の重み×128盤面、Neural-1/2計768比較で、抽出、局所出力、連結、価値、"
    yield "全合法手Q値、最良手がビット一致した。TD目標、loss、勾配、更新重み、Adamも一致。"
    yield "旧/新に許容誤差は使わず、既存数学参照のatol=2e-6、rtol=1e-7も変更していない。"
    yield "登録原本の数学参照rtolには1e-5との誤記があった。原本を残して訂正記録を追加した。"
    yield "その欄は旧/新の合否判定には使用しておらず、許容差の事後緩和は行っていない。"
    yield ""
    yield "新規技術seedで旧版・高速版・途中再開の各24ゲーム、計72ゲームを再生照合した。"
    yield (
        f"各{technical['steps_each']:,}手、{technical['updates_each']}更新。操作、出現、得点、"
        "自然終了/打切り、TD記録、オンライン/ターゲット、Adam、FIFO、各乱数が一致した。"
    )
    yield "Adamはシリアライズ容器の差を除き、復号した全テンソルを符号付きゼロも含めて照合した。"
    yield "13ゲーム目の7手で中断し、確定済みCPU・実経過の値を再開開始値にそのまま引き継いだ。"
    yield "完了ゲームの再実行、checkpoint上書き、optimizerやバッファの再初期化は行っていない。"
    yield ""
    yield "| 24ゲーム全処理 | 旧版 | 高速版 |"
    yield "|---|---:|---:|"
    for label, metric in (
        ("実経過 秒", "seconds"),
        ("ゲーム/秒", "games"),
        ("操作/秒", "moves"),
        ("勾配更新/秒", "updates"),
    ):
        values = []
        for name in ("old", "continuous"):
            seconds = technical["runs"][name]["seconds_including_save"]
            value = {
                "seconds": seconds,
                "games": 24 / seconds,
                "moves": technical["steps_each"] / seconds,
                "updates": technical["updates_each"] / seconds,
            }[metric]
            values.append(value)
        yield f"| {label} | {values[0]:.3f} | {values[1]:.3f} |"
    yield ""
    yield "最初の8ゲーム区間は初回ゲームカーネル準備等の影響を分離できない。"
    yield "この全処理の合計差を定常的な高速化率には使わず、保存費用を配分した3区間の"
    yield (
        f"最大比{technical['training_ratio']:.6f}（短縮"
        f"{100 * (1 - technical['training_ratio']):.2f}%）を学習外挿に使った。"
    )
    yield "TD更新の中央値・P75・P95（3ラウンドを別々に記録、単位ms）は次のとおり。"
    yield ""
    for name, profile in (("旧版", baseline), ("高速版", optimized)):
        values = [
            [round(row["td_update_128"][f] / 1e6, 4) for f in ("median_ns", "p75_ns", "p95_ns")]
            for row in profile["rounds"]
        ]
        yield f"- {name}: `{values}`"
    yield ""
    yield "## 固定予算ゲート"
    yield ""
    yield "| 項目 | 外挿/実測 秒 |"
    yield "|---|---:|"
    for key, label in (
        ("training_seconds", "15,000学習"),
        ("local_evaluation_seconds", "局所1,800評価"),
        ("first_generation_seconds", "第一世代1,000評価"),
        ("technical_seconds", "今回の全研究実測"),
        ("reserve_seconds", "安全停止予約"),
        ("forecast_seconds", "研究総外挿"),
        ("postflight_hash_reserve_seconds", "事後SHA-256予約"),
        ("test_build_replay_audit_reserve_seconds", "テスト・ビルド・再生・監査予約"),
        ("whole_phase_forecast_seconds", "Phase全体外挿"),
    ):
        yield f"| {label} | {gate[key]:,.2f} |"
    yield ""
    yield (
        f"研究1,750秒ゲート: **{'PASS' if gate['conditions']['research_forecast'] else 'HOLD'}**。"
        "Phase全体6,900秒ゲート: "
        f"**{'PASS' if gate['conditions']['phase_forecast'] else 'HOLD'}**。"
    )
    yield "初期読込み・準備も過小評価しないよう、セッション実経過に180秒を保守的に加算した。"
    yield "前回の学習手数成長と評価1.10倍、第一世代5モデルの同じ既存実測を継承した。"
    yield "全14条件・17,800ゲーム、安全停止、保存、全数再生、全件ハッシュ、検査・監査を予約。"
    yield "Phase全体の予約は既に完了したテストの一部を重ねて含む保守的な上限である。"
    old = gate["baseline_local_training_evaluation_seconds"]
    new = gate["optimized_local_training_evaluation_seconds"]
    yield (
        f"局所型の学習+評価外挿は{old:.2f}→{new:.2f}秒"
        f"（短縮率{100 * (1 - new / old):.2f}%）。15%短縮の努力目標には達していない。"
    )
    yield (
        f"容量外挿{gate['forecast_artifact_bytes'] / 1024**2:.2f} MiB、"
        f"研究Python最大RSS {gate['technical_peak_python_rss_bytes'] / 1024**2:.2f} MiB。"
    )
    yield "正式seedはPhase 7.18で未使用であることを確認して維持し、試運転には使っていない。"
    yield ""
    yield "## 性能結果と次の候補"
    yield ""
    yield "正式な1,000/3,000/5,000時点比較、得点差、成長曲線、第一世代との共通seed比較は未測定。"
    yield "2048・4096到達件数も正式ゲーム0件のため未測定（率の分母は0）。"
    yield (
        f"技術試験は各24ゲーム中2048到達{technical['technical_2048']}、"
        f"4096到達{technical['technical_4096']}。3走行は同じ軌跡であり独立性能評価ではない。"
    )
    yield "HOLDのため新しい観戦画面は追加せず、既存EVOLUTION ARENAと99面アリーナを維持した。"
    yield ""
    yield "| 次Phaseの候補 | 得られるもの | 残る条件 |"
    yield "|---|---|---|"
    yield (
        "| 新規3系統×3,000ゲーム | 複数系統の1,000→3,000成長曲線 | "
        "5,000時点は未評価。再登録と予算再見積りが必要 |"
    )
    yield (
        "| 学習と独立評価を明確に分離 | 学習後のモデル凍結、seed保護、段階別費用 | "
        "総処理量自体は減らない |"
    )
    yield (
        "| 効率的な価値ネットワークの研究 | TD・推論の費用低減を検証 | "
        "構造変更となり別の同条件比較が必要 |"
    )
    yield ""
    yield "次は3,000ゲームの曲線調査と段階分離を組み合わせる案を推奨する。"
    yield "全件監査の費用を含めて再見積りする。"
    yield "速度変動とTD更新費用は残課題。追加最適化・追加学習・次Phaseには着手せず停止する。"
    yield ""
    yield "## 完了監査"
    yield ""
    yield f"旧資産{protected:,}件のSHA-256は事前・事後で一致した。"
    yield "基準コミットの既存ファイルにも変更はない。"
    yield (
        f"pytest {tests['tests']}件、欠落・重複・skipなし。旧99面アリーナ14件は"
        f"{len(tests['legacy_timed_attempts'])}試行で成功。"
    )
    yield (
        "ruff lint、変更ファイルの書式、wheel成功。"
        f"既存書式指摘{quality['legacy_format_findings']}件を維持。"
    )
    yield "初回の照合ラッパーは継承件数の組立誤りで処理前に停止した。修正後に全件照合を完了した。"
    yield "失敗記録は保存し、経過時間や予算から除外していない。旧資産への書込みはなかった。"
    yield (
        f"研究累積{resources['research_seconds']:.2f}秒、保守的なPhase全体"
        f"{resources['phase_seconds']:.2f}秒、"
        f"新規成果物{resources['artifact_bytes'] / 1024**2:.2f} MiB、"
        f"監視Pythonツリー最大RSS {resources['max_tree_rss_bytes'] / 1024**2:.2f} MiB。"
    )
    yield "最大2論理CPU、数値計算1スレッド。全プロセスの終了を確認し、ローカルコミットで確定する。"
    yield "GitHubへのpushは行わない。最終コミットIDとclean確認は完了応答に記載する。"
    yield ""
    yield (
        "[事前登録](phase719-protocol.md) / [固定条件](../configs/phase719-plan.json) / "
        "[ゲート](../artifacts/phase719/technical-gate.json) / "
        "[完了監査](../artifacts/phase719/completion-audit.json)"
    )


def finish():
    gate, technical = read("technical-gate"), read("technical")
    assert not gate["passed"] and not gate["conditions"]["research_forecast"]
    assert read("protection-before") == read("protection-after")
    assert read("additional-baseline-before") == read("additional-baseline-after")
    assert read("tests")["tests"] == 661 and read("tests")["baseline_preserved"]
    assert read("adam-bits")["bitwise"] and technical["all_72_replayed"]
    assert read("quality")["new_format_findings"] == 0
    for path, expected in read("closing-quality-corrected")["source_sha256"].items():
        assert sha(Path(path).read_bytes()) == expected, path
    assert not (RUN / "study").exists()
    changed_old = subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=CDMRTUXB", BASE]
    )
    assert not changed_old.strip(), changed_old
    records = {
        p.stem.removesuffix("-resources"): json.loads(p.read_bytes())
        for p in ROOT.glob("*-resources.json")
    }
    failures = {k: r for k, r in records.items() if r["returncode"]}
    assert (
        set(failures) == {"protection-before"} and failures["protection-before"]["returncode"] == 1
    )
    # Exclude this live audit wrapper only; every completed command is reconciled.
    assert all(r["stop_reason"] is None for r in records.values())
    added = subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=A", BASE], text=True
    ).splitlines()
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"], text=True
    ).splitlines()
    source_bytes = sum(
        Path(p).stat().st_size
        for p in set(added + untracked)
        if ROOT not in Path(p).parents and RUN not in Path(p).parents and Path(p).is_file()
    )
    resources = {
        "research_seconds": research_spent(),
        "phase_seconds": phase_elapsed(),
        "artifact_bytes": bytes_used(ROOT, RUN) + source_bytes,
        "additional_source_bytes": source_bytes,
        "max_tree_rss_bytes": max(r["peak_tree_rss_bytes"] for r in records.values()),
    }
    assert resources["research_seconds"] < 240
    assert resources["phase_seconds"] < 7200
    assert resources["artifact_bytes"] < 2 * 1024**3
    assert resources["max_tree_rss_bytes"] < 1024**3
    protected = read("protection-after")["files"] + read("additional-baseline-after")["files"]
    text = "\n".join(report(gate, technical, protected, resources)) + "\n"
    with Path("docs/phase719-report.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    write_json(
        ROOT / "completion-audit.json",
        {
            "baseline": BASE,
            "preregistration": technical["source"],
            "decision": "technical-only",
            "formal_training_games": 0,
            "formal_evaluation_games": 0,
            "technical_games": 72,
            "technical_replays": 72,
            "bitwise_equivalence": True,
            "technical_2048_each": technical["technical_2048"],
            "technical_4096_each": technical["technical_4096"],
            "protected_files": protected,
            "tests": 661,
            "gate_conditions": gate["conditions"],
            "recorded_setup_failures": list(failures),
            "phase_start_preparation_reserve_seconds": 180,
            **resources,
            "report_sha256": sha(Path("docs/phase719-report.md").read_bytes()),
            "push_permitted": False,
            "stop_after_phase": True,
        },
    )


if __name__ == "__main__":
    {"state-bits": state_bits, "quality": closing_quality, "finish": finish}[sys.argv[1]]()
