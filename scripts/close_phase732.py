"""Seal diagnosis and an unimplemented next-experiment proposal."""

# ruff: noqa: E501
from pathlib import Path

import numpy as np

from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase720_config import read
from scripts.phase726_run import unpack
from scripts.phase732_guard import BASE, ROOT, RUN, phase_seconds, research_seconds


def main():
    before, after = [read(ROOT / f"protection-{s}.json") for s in ("before", "after")]
    assert before == after and after["unchanged"]
    assert read(ROOT / "tests.json")["tests"] == 666
    quality = next(
        read(p)
        for p in sorted(ROOT.glob("quality*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if "source_sha256" in read(p)
    )
    assert all(sha(Path(p).read_bytes()) == s for p, s in quality["source_sha256"].items())
    d = read(ROOT / "diagnosis.json")
    reg = read(ROOT / "registration.json")
    for m in reg["models"] + reg["B_reference_models"]:
        assert sha(Path(m["path"]).read_bytes()) == m["container_sha256"]
        assert sha(Path(m["checkpoint_path"]).read_bytes()) == m["checkpoint_sha256"]
    resources = {p.stem: read(p) for p in ROOT.glob("*-resources.json")}
    assert all(r["returncode"] == 0 and not r["stop_reason"] for r in resources.values())
    proposal = {
        "status": "DESIGN_ONLY_NOT_IMPLEMENTED",
        "candidate": "A: own-model high-state curriculum",
        "hypothesis": "Fresh self-generated 2048 states improve normally started independent play under matched real TD transitions; does not assume experience alone is sufficient",
        "parents": "All three A5000 checkpoints; no selection; paired normal control and curriculum",
        "arms": {
            "control": "100% normal starts",
            "curriculum": "90% normal +10% high starts by episode-start draw",
        },
        "lineages": 3,
        "real_transitions_per_model": 300000,
        "total_learning_transitions": 1800000,
        "unchanged": "one-step collection epsilon0.1, original online TD alpha0.1/17, gamma1, merge/1024, no bonus, no teacher",
        "source_collection": "Future phase only: each own frozen A5000 model fixed2 search epsilon0, at most100 fresh training-only collection games, first32 unique legal post-spawn boards at first2048; at least16 per lineage or HOLD. Count acquisition CPU and transitions for both arms. Never use Phase731 evaluation boards or diagnostic samples for learning.",
        "start_validity": "Authentic legal post-spawn boards; save source tape/hash and board; independent fresh environment/exploration streams; prefix score excluded and continuation score starts0; no prefix reward duplication",
        "splits": "Separate acquisition, curriculum selection RNG, online exploration, normal training, development checks and fresh common200 confirmation seeds. Historical diagnosed seeds ineligible. Register exact unused seeds before implementation experiment.",
        "evaluation": "All6 frozen final models, normal initial boards, fixed2 epsilon0 no updates cap12000; 1200 games; no midpoint selection",
        "primary": "Paired curriculum-control mean raw merge score; shared200-seed paired bootstrap20000 and separate3-lineage reference95%",
        "success": "Primary shared-seed95 lower>0 and positive in all3 lineages; report3-lineage reference interval and arrival rates. High experience increase alone insufficient; otherwise HOLD.",
        "safety": "Keep or tighten Phase731 mean-abs value56.5742/TD3.6566 warnings; value300/TD30 means, point1000, weight500, nonfinite stop; window4096, persist full active state; preserve time/RSS/disk caps.",
        "forecast": {
            "learning_cpu_seconds": 365,
            "learning_wall_seconds": 576,
            "acquisition_wall_seconds": 120,
            "evaluation_wall_seconds": 300,
            "replay_statistics_seconds": 180,
            "safety_seconds": 150,
            "research_seconds": 1326,
            "artifact_bytes": 850000000,
            "rss_bytes": 800000000,
            "must_remeasure_gate": True,
        },
        "technical_checks": [
            "authentic start and score reset",
            "no evaluation-data leakage",
            "exact300000 real updates including partial episode",
            "terminal vs truncation bootstrap",
            "RNG checkpoint exact resume",
            "no virtual update",
            "duplicate-address semantics unchanged",
            "paired CPU/transition accounting including acquisition",
        ],
        "alternatives": {
            "B": "behavior-consistent actual n-step/SARSA targets; true trajectory rewards, not expectimax2 TD; changes credit assignment and needs independent mathematical tests",
            "C": "stage-dependent value heads/high-tile-aware encoding; current ranks2048/4096 already distinct, so representation replacement alone unproven",
            "D": "longer same learner: limited observed growth; two training stages redistribute budget, do not reduce total work",
        },
    }
    write_json(ROOT / "phase733-proposal.json", proposal)
    known_cpu = d["cpu_seconds"]
    previous = read("artifacts/phase731/cost-accounting.json")
    previous.pop("total")
    terminal = read("runs/phase731/terminal-proof.json")
    for k in ("phase_seconds", "artifact_bytes"):
        previous["phase731"][k] = terminal[k]
    current = {
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "recorded_cpu_seconds": known_cpu,
        "cpu_scope": "Diagnostic process loop only; validation and hash CPU unknown",
        "artifact_bytes": sum(
            p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file()
        ),
        "max_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources.values()),
        "technical_games": 0,
        "formal_training_games": 0,
        "formal_evaluation_games": 0,
    }
    previous["phase732"] = current
    keys = (
        "research_seconds",
        "phase_seconds",
        "recorded_cpu_seconds",
        "artifact_bytes",
        "technical_games",
        "formal_training_games",
        "formal_evaluation_games",
    )
    total = {k: sum(r[k] for r in previous.values()) for k in keys}
    total["cpu_is_recorded_component_lower_bound"] = True
    previous["total"] = total
    write_json(ROOT / "cost-accounting.json", previous)
    rows = d["fixed_board_comparisons"]
    groups = {}
    for m in reg["models"] + reg["B_reference_models"]:
        rr = [r for r in rows if r["model"] == m["id"]]
        groups[m["id"]] = {
            "mean_V": float(np.mean([r["V"] for r in rr])),
            "mean_realized_scaled": float(np.mean([r["future_realized_scaled"] for r in rr])),
            "mean_unvisited": float(np.mean([r["unvisited_fraction"] for r in rr])),
            "one_two_choice_disagreements": sum(r["orders"][0][0] != r["orders"][1][0] for r in rr),
        }
    write_json(ROOT / "fixed-board-summary.json", groups)
    contains = {}
    codes = np.arange(65536)
    for m in reg["models"] + reg["B_reference_models"]:
        h = unpack(read(m["checkpoint_path"])["address_hits"], np.uint32, (17, 65536))
        contains[m["id"]] = {}
        for tile in (1024, 2048, 4096):
            mask = np.logical_or.reduce(
                [((codes // 16**j) % 16) == tile.bit_length() - 1 for j in range(4)]
            )
            contains[m["id"]][str(tile)] = {
                "available": int(mask.sum() * 17),
                "visited": int((h[:, mask] > 0).sum()),
                "references": int(h[:, mask].sum()),
                "per_pattern_visited": (h[:, mask] > 0).sum(axis=1).tolist(),
            }
    write_json(ROOT / "contains-tile-coverage.json", contains)
    changes = {}
    selected = read(ROOT / "fixed-samples.json")["samples"]
    lookup = {(r["model"], r["sample"]): r for r in rows}
    for lineage in range(3):
        stages = {m["training_games"]: m["id"] for m in reg["models"] if m["lineage"] == lineage}
        for left, right in ((3000, 3500), (3500, 4000), (4000, 5000), (3000, 5000)):
            pairs = [
                (lookup[stages[left], i], lookup[stages[right], i]) for i in range(d["samples"])
            ]
            delta = np.array([b["V"] - a["V"] for a, b in pairs])
            changes[f"{lineage}:{left}-{right}"] = {
                "mean_value_change": float(delta.mean()),
                "value_change_quantiles": np.quantile(delta, [0, 0.25, 0.5, 0.75, 1]).tolist(),
                "Q1_choice_changes": sum(a["orders"][0][0] != b["orders"][0][0] for a, b in pairs),
                "Q2_choice_changes": sum(a["orders"][1][0] != b["orders"][1][0] for a, b in pairs),
                "by_stratum": {
                    k: float(delta[[s["stratum"] == k for s in selected]].mean())
                    for k in {s["stratum"] for s in selected}
                },
            }
    write_json(ROOT / "stage-changes.json", changes)
    text = f"""# Phase 7.32 — 学習停滞診断と次世代方式の設計

基準 `{BASE}`。新規学習・評価・診断ゲーム各0、モデル更新0。全軌跡を1ゲームずつ処理し、固定層別標本{d["samples"]}盤面へ全12時点モデルと参考B3モデルを適用した。層は実Afterstate最大指数≤8、9、10、11、12、≥13、学習/評価別、各最大4。空層は補充していない。抽出RNG・対象モデルSHA・データ・指標は正式解析前の[登録](../artifacts/phase732/registration.json)で固定した。[標本](../artifacts/phase732/fixed-samples.json)には出典・seed・操作位置を保存。過去の共通200評価seedを診断済み台帳に記録し、将来の未使用確認seedには使わない。

## 配置表とカバー率

17パターン×4セル、base16、指数min(rank,15)。1024・2048・4096（rank10/11/12）は区別される。32768以上はrank15にクリップされるが、今回の2048/4096不足の直接説明にはならない。パターン外の配置は識別せず、異なる盤面が局所特徴を共有する。パターンのセル番号は診断JSONに保存した。重みが初期値と同じことから訪問を推定せず、checkpoint参照履歴を使用した。

|モデル|訪問アドレス/1114112|未訪問率|2048含有パターン訪問数|4096含有パターン訪問数|参照回数|
|---|---:|---:|---:|---:|---:|
"""
    for name, c in d["coverage"].items():
        text += f"|{name}|{c['visited']}|{c['unvisited_fraction']:.2%}|{c['rank_coverage']['2048']['visited']}|{c['rank_coverage']['4096']['visited']}|{c['references']}|\n"
    text += "\nパターン別カバー率、1024/2048/4096等の利用可能数・参照数・数値変更数・重み分布は[diagnosis.json](../artifacts/phase732/diagnosis.json)。数値変更maskは保存された区間内の履歴であり生涯累積ではない。保存されていないアドレス別符号付き更新総和・生涯数値変更数は未確認。\n\n|系統|3000→5000新規アドレス|追加参照|既訪問への参照|上位1%アドレスへの追加参照率|重み変化L2|\n|---|---:|---:|---:|---:|---:|\n"
    for b, c in d["growth3000_5000"].items():
        text += f"|{b}|{c['new_unique']}|{c['additional_references']}|{c['references_to_previously_known']}|{c['top_1percent_address_reference_share']:.2%}|{c['weight_delta_l2']:.3f}|\n"
    text += "\n## 同一盤面比較と価値規模\n\n標本は等確率の全体平均ではなく層別診断用である。Vは実行後Afterstate、実現継続得点は現在の合体報酬を除いた将来合体得点÷1024。Q1/Q2は行動前盤面の即時報酬をそれぞれ一度だけ加える。実現値は保存された当時の方策・出現乱数に依存し、最適価値や別行動の真値ではない。\n\n|モデル|標本平均V|実現継続得点/1024|標本未訪問参照率|1手/2手選択差件数|\n|---|---:|---:|---:|---:|\n"
    for n, c in groups.items():
        text += f"|{n}|{c['mean_V']:.3f}|{c['mean_realized_scaled']:.3f}|{c['mean_unvisited']:.2%}|{c['one_two_choice_disagreements']}|\n"
    text += """
全合法手の報酬・Q1/Q2・順位・最良次点差・時点間V・仮想leaf未訪問率を診断JSONに保存した。固定標本の仮想leafだけを参照し、実経験と混ぜていない。実軌跡の最大タイル・空き・合法手・高タイル位置・パターン履歴・初到達後生存はdistributionsに集計した。到達件数0は不可能性を意味しない。

## A/Bの安定性と停滞仮説

Aの100ゲーム区間では予測平均が約19→33、絶対TD平均約0.72〜0.77→1.18〜1.25へ増加。非有限値・警告0は長期安定性を保証しない。Bは既存記録で予測平均約27→8886〜9832、絶対TDも著増し、独立性能が6611.81点まで低下した。全体の価値上昇、パターン別最大絶対重み/L2、行動順位変化、TD上昇、性能低下を別項目として扱った。A/Bの全既存区間の分位点・ターゲット・更新量・得点は診断JSONのA_stability/AB_referenceに保持した。

オンラインTDの目標は実タイル出現後の1手最大値。Aは1手epsilon-greedy、Bは2手epsilon-greedyであり、特にBでは経験収集方策と目標方策が一致しない。局所特徴の共有、ブートストラップ、経験分布の変化との関連はあるが、値膨張の原因はこの観察だけでは特定できない。高タイル経験不足仮説は実訪問・未訪問分布から検討できるが、経験だけ増やせば性能が上がるとは結論しない。3000→5000の平均差144.35点、共通seed区間が0を含むことから、従来方式の単純な長期育成を優先する根拠は弱い。

## 過去研究との重複と次の推奨

Phase6は2048以上の特徴エイリアスがあった。Phase6.1はV2で高タイルを区別したが8192経験不足が残った。Phase6.2では自己生成4096開始とV1/V2を2×2、Phase6.3では通常開始90%+分岐10%/75%+25%を既に実施している。従ってカリキュラム自体を新規手法とは主張しない。根拠は configs/phase62-plan.json、configs/phase63-plan.json、artifacts/phase63/phase62-diagnosis.json。旧報告の一部は文字が欠損しており、確定設定と数値成果物を優先した。旧方式は合体点の直接学習・2048ボーナス4096・旧V1/V2、今回は報酬/1024・ボーナスなし・Afterstate・既存17パターンオンラインTDであり同じ実験ではない。Phase7.22の世代間診断と同様、表現と学習方式・探索費用を交絡させない。

推奨は候補Aの限定的な再検証。高タイル局面を通常開始評価から流用せず、自身の凍結モデルによる新規学習専用収集から取得する。候補Bの実報酬n-step・目標方策整合は有力な代替だが、2手探索TDとは別の更新式研究である。候補Cは現在2048/4096を区別できているため単純なエンコード拡大の根拠が弱く、段階別headは境界・未学習値・過去Phase6との比較が必要。候補Dは段階分離で総費用が減るわけではない。

## Phase7.33設計案（未実装）

全3系統A5000から通常開始対照と90%通常/10%高タイル開始を分岐。各モデル実30万遷移、計180万更新。既存1手経験収集・epsilon0.1・TD式・学習率・報酬を維持する。次Phaseの学習専用取得は各系統最大100ゲーム、自身の固定2手方策で最初の2048到達直後の合法な実盤面を最大32件採用し、16件未満ならHOLD。今回の評価軌跡・診断盤面は学習に使わない。取得費用も双方に共通計上する。開始得点は0、過去prefix報酬を加えず、合法状態・新規独立出現/行動RNG・状態SHA・出典を保持する。全遷移数を一致させ、上限時の実行中ゲームとbootstrapを保存する。

正式評価は全6モデル×新規共通200seed＝1200ゲーム、通常初期盤面、固定2手epsilon0・更新なし・12000手上限。主要比較は対応平均合体得点差。共通seed95%下限>0かつ3系統すべて正を成功基準とし、独立3系統参考区間と到達率も併記する。高タイル経験増加だけでは成功とせず、それ以外はHOLD。停止はPhase731の基準を維持/厳格化し、非有限値や値規模異常で完全保存して止める。具体的なデータ分離、停止閾値、技術検証項目は[設計JSON](../artifacts/phase732/phase733-proposal.json)。概算研究1326秒、成果物850MB、RSS800MB。高タイル局面でゲーム長・更新費用が増えるので、実装前技術計測と再ゲートが必須。正確な新seedは将来の正式登録で未使用性を確認して固定する。今回実装・取得・学習・評価は一切開始していない。
"""
    text += "\n段階別価値表はPhase6.16R/6.18でも実施済み。Phase6.18は実4096到達後に凍結Stage2を0/10/25/100%混合し、仮想leafだけでは切り替えない設計で、既定Stage1を維持して独立確認までHOLDとしていた（docs/phase618-report.md、configs/phase618-plan.json）。候補Cはその焼き直しを避け、今回のAfterstate TD・段階境界・目標値の整合を別途検証する必要がある。Phase6.3の4096率はA7.2%、10%分岐B8.3%、25%分岐C8.1%で、B−A/C−Aの区間は0を含んだ。高タイル開始で自動的に通常開始性能が改善するという過去の証拠は得られていない。\n"
    text += f"\n## 予算と完了監査\n\n研究{current['research_seconds']:.2f}/1800秒、全体{current['phase_seconds']:.2f}/7200秒、記録診断CPU{known_cpu:.2f}秒、最大RSS{current['max_rss_bytes']:,}bytes、新規成果物{current['artifact_bytes']:,}bytes。今回休止0秒（中断時は累積を維持）。[累積費用](../artifacts/phase732/cost-accounting.json)の未記録CPUは不明のまま。研究開始ゲートは[budget-gate.json](../artifacts/phase732/budget-gate.json)。旧資産{after['unique_files']:,}ファイル全件SHA-256事前事後一致。666pytest、最終監査ソースSHA一致のruff/変更書式/wheel成功、既存書式指摘67件増加なし。モデル/完全checkpoint/旧AI/99面とEVOLUTION ARENA/既定設定に変更なし。Phase733へ着手せず、pushせず停止する。\n"
    text += "\n## 診断で支持された観測と限界\n\nAの全12時点モデルでは2048/4096含有パターンの訪問0。B1だけ2048含有アドレス270件を学習していたが、B全体の性能改善には結び付かなかった。Aの3000→5000で新規訪問は各系統13,533〜15,127件、追加参照の約99.4%が既訪問へ、全アドレス空間上位1%が約82.4〜82.6%を占めた。全空間の未訪問約90%だけでは欠陥とは判定しないが、実評価で使う高タイル局面の未学習は具体的な分布不一致である。\n\n同一32盤面でもA平均Vは約9〜10から21〜24、Bは約9743〜11297であり、値増加は当時の訪問盤面分布の違いだけでは説明できない。実現継続得点は同じ保存軌跡由来だが、各凍結モデルの真の反実仮想価値ではなく校正誤差の厳密な推定にはならない。各系統・段階・層のV差とQ1/Q2選択変化は[stage-changes.json](../artifacts/phase732/stage-changes.json)。高タイル未学習と既存配置の反復更新は支持されるが、価値膨張の因果機序、カリキュラムの有効性、将来の長期収束は未確認である。この不足を一つだけ操作する候補Aの対照実験を推奨し、結果が不十分ならHOLDとする。\n"
    text += "\n重みのパターン別二乗和で最大の1表が占める割合は、A5000で約17.95〜18.21%、Bで約12.90〜13.09%。Bの最大絶対重みは約7019〜8200、A5000は約12.61〜13.18であり、Bの異常な規模は単一パターン表だけへの集中ではない。ただし重み二乗和は実訪問頻度を重み付けした寄与ではなく、全盤面に一様な増加があるとの主張には使わない。\n"
    text += "\n分類の範囲：diagnosis.jsonのrank_coverageは「パターン内最大タイル」別である。より大きいタイルと同居する場合も含む文字どおりの1024/2048/4096含有集計は[contains-tile-coverage.json](../artifacts/phase732/contains-tile-coverage.json)に別保存した。各クラスの利用可能アドレス数・実参照数・訪問数・パターン別訪問数を区別している。今回のAではどちらの定義でも2048/4096の訪問0という結論は同じである。\n"
    report = Path("docs/phase732-report.md")
    report.write_text(text, encoding="utf8", newline="\n")
    assert (
        current["research_seconds"] < 1800
        and current["phase_seconds"] < 7200
        and current["artifact_bytes"] < 2 * 1024**3
        and current["max_rss_bytes"] < 1024**3
    )
    write_json(
        ROOT / "completion-audit.json",
        {
            "baseline": BASE,
            "status": "COMPLETE",
            **current,
            "old_assets": after,
            "new_training_games": 0,
            "new_evaluation_games": 0,
            "new_diagnostic_games": 0,
            "quality_source_sha256": quality["source_sha256"],
            "report_sha256": sha(report.read_bytes()),
            "phase733_started": False,
            "push_performed": False,
        },
    )


if __name__ == "__main__":
    main()
