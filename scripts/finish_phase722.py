"""Report exploratory diagnostics and seal the phase without new gameplay."""
# ruff: noqa: E501 -- literal scientific report tables retain one row per line.

import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from learning_2048.afterstate.local_value import PATTERNS
from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import sha
from scripts.phase720_config import read
from scripts.phase722_guard import BASE, ROOT, RUN, phase_seconds, research_seconds


def main():
    assert read(ROOT / "protection-before.json") == read(ROOT / "protection-after.json")
    assert read(ROOT / "tests.json")["tests"] == 666
    quality = read(ROOT / "quality-reviewed.json")
    assert quality["lint"] and quality["new_format_findings"] == 0
    exp = read(ROOT / "experience.json")
    comparison = read(ROOT / "comparison.json")
    sample = read(ROOT / "samples.json")["boards"]
    models = comparison["models"]
    actions = comparison["actions"]
    stages = read(ROOT / "stage-experience.json")
    representations = read(ROOT / "global-representation.json")
    tuples = np.array([r["after"] for r in sample])[:, PATTERNS].reshape(-1, 4)
    distinct_pairs = int(np.sum(np.any(tuples[1:] != tuples[:-1], axis=1)))
    diagnosis = {}
    for source in ("training", "evaluation"):
        groups = [g for k, g in exp["groups"].items() if k.startswith(source + "/")]
        hist = np.sum([g["max_rank"] for g in groups], axis=0)
        diagnosis[source] = {
            "visits": int(hist.sum()),
            "ge1024": int(hist[10:].sum()),
            "ge2048": int(hist[11:].sum()),
        }
    diagnosis["lineages"] = {
        c: {
            str(n): {
                "mae": models[f"phase720-local-{c}-games-{n}"]["error"]["mae"],
                "bias": models[f"phase720-local-{c}-games-{n}"]["error"]["bias"],
                "saturation": models[f"phase720-local-{c}-games-{n}"]["saturation_abs_gt_099"],
                "td_abs_mean": models[f"phase720-local-{c}-games-{n}"]["frozen_sample_td"][
                    "absolute_error"
                ]["mean"],
                "spearman": models[f"phase720-local-{c}-games-{n}"]["continuation_spearman"],
                "two_ns": models[f"phase720-local-{c}-games-{n}"]["timing_ns"]["two"],
            }
            for n in (0, 1000, 2000, 3000)
        }
        for c in "abc"
    }
    diagnosis["sample_max_rank_counts"] = {
        str(k): sum(r["max_rank"] == k for r in sample)
        for k in sorted({r["max_rank"] for r in sample})
    }
    diagnosis["all_local_sample_values_finite"] = all(
        m["finite"] for n, m in models.items() if n.startswith("phase720")
    )
    diagnosis["nonidentical_adjacent_pair_denominator_all_models"] = distinct_pairs * 12
    diagnosis["near_feature_pair_count"] = comparison["near_feature_pair_count"]
    write_json(ROOT / "diagnosis-summary.json", diagnosis)
    examples = [
        "# 保存盤面の比較例",
        "",
        "方向indexは上0・右1・下2・左3。値の単位が異なるため順位だけを横断比較する。",
    ]
    for label, predicate in (
        ("学習由来", lambda r: r["source"] == "training"),
        (
            "局所型評価由来",
            lambda r: r["source"] == "evaluation" and r["model"].startswith("phase720"),
        ),
        ("第一世代評価由来", lambda r: r["model"].startswith("legacy")),
    ):
        i, row = max(
            ((i, r) for i, r in enumerate(sample) if predicate(r)),
            key=lambda item: item[1]["max_rank"],
        )
        examples += [
            f"## {label}",
            "",
            f"sample={i}, model={row['model']}, seed={row['seed']}, step={row['step']} (0-based)",
            "",
            "```text",
        ]
        tiles = [0 if x == 0 else 2**x for x in row["board"]]
        examples += [str(tiles[j : j + 4]) for j in (0, 4, 8, 12)] + [
            "```",
            "",
            "| モデル | 1手順位 | 2手順位 | 2手最良と次点差（モデル固有単位） |",
            "|---|---|---|---:|",
        ]
        for name in models:
            if name.startswith("phase720") and not name.endswith("-3000"):
                continue
            a = actions[name][i]
            examples.append(f"| {name} | {a['rank_one']} | {a['rank_two']} | {a['best_gap']} |")
    Path("docs/phase722-examples.md").write_text("\n".join(examples) + "\n", encoding="utf-8")
    controls = [n for n in models if not n.startswith("phase720")]
    high = read("artifacts/phase721/high-tiles.json")["records"]
    survival = {
        name: {"games": len(values), "mean_survival_moves": float(np.mean(values))}
        for name in {r["model_id"] for r in high}
        if (
            values := [
                r["survival_moves"] for r in high if r["model_id"] == name and r["tile"] == 2048
            ]
        )
    }
    write_json(ROOT / "high-tile-survival.json", survival)
    consensus = []
    for i in range(len(sample)):
        votes = [actions[n][i]["rank_two"][0] for n in controls]
        consensus.append(max(range(4), key=lambda a: (votes.count(a), -a)))
    agreements = {}
    for name, rows in actions.items():
        agreements[name] = {
            str(rank): {
                "boards": sum(r["max_rank"] == rank for r in sample),
                "disagreement": float(
                    np.mean(
                        [
                            rows[i]["rank_two"][0] != consensus[i]
                            for i, r in enumerate(sample)
                            if r["max_rank"] == rank
                        ]
                    )
                ),
            }
            for rank in sorted({r["max_rank"] for r in sample})
        }
    write_json(
        ROOT / "action-disagreement.json",
        {
            "reference": "fixed-five plurality, not optimal policy",
            "by_max_rank": agreements,
            "one_two_disagreement_by_max_rank": {
                name: {
                    str(rank): float(
                        np.mean(
                            [
                                rows[i]["rank_one"][0] != rows[i]["rank_two"][0]
                                for i, r in enumerate(sample)
                                if r["max_rank"] == rank
                            ]
                        )
                    )
                    for rank in sorted({r["max_rank"] for r in sample})
                }
                for name, rows in actions.items()
            },
        },
    )
    fig = Figure(figsize=(12, 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    keys = list(exp["groups"])
    previous = np.zeros(len(keys))
    for low, high, label in ((0, 9, "<=256"), (9, 10, "512"), (10, 11, "1024"), (11, 18, ">=2048")):
        values = np.array(
            [
                sum(exp["groups"][k]["max_rank"][low:high]) / sum(exp["groups"][k]["max_rank"])
                for k in keys
            ]
        )
        ax.bar(np.arange(len(keys)), values, bottom=previous, label=label)
        previous += values
    ax.set(
        xticks=np.arange(len(keys)), xticklabels=keys, ylabel="Fraction of actual afterstate visits"
    )
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.legend()
    fig.savefig(ROOT / "visit-distribution.png", dpi=150)
    fig = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    local_names = [n for n in models if n.startswith("phase720")]
    image = ax.imshow(
        [[agreements[n][r]["disagreement"] for r in agreements[n]] for n in local_names],
        vmin=0,
        vmax=1,
        aspect="auto",
    )
    ax.set(
        yticks=range(len(local_names)),
        yticklabels=local_names,
        xticks=range(len(agreements[local_names[0]])),
        xticklabels=list(agreements[local_names[0]]),
        xlabel="Maximum tile rank",
        title="Same-board action disagreement with fixed-five plurality",
    )
    fig.colorbar(image, ax=ax)
    fig.savefig(ROOT / "action-disagreement.png", dpi=150)
    architecture = """| 項目 | 第一世代固定5モデル | 局所特徴型 |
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
"""
    Path("docs/phase722-implementation.md").write_text(
        "# 実装比較\n\n" + architecture + "\n根拠: learning_2048_phase61/{model,kernel}.py、"
        "learning_2048_phase610/expectimax_fast.py、src/learning_2048/afterstate/{local_value,local_fast,training}.py、"
        "scripts/phase716_learning.py、configs/{phase63,phase720}-plan.json、artifacts/phase63/summary.json。\n"
        "Phase7.12は高タイル経験の不足、7.13は深い収集だけでの改善を支持せず、7.14はゲートHOLD、"
        "7.15は2手目標にseed単位の改善があったが独立3組区間は0を含む。"
        "7.16/17はMLPに対する局所型の比較であり第一世代との原因分離実験ではない。\n",
        encoding="utf-8",
    )
    spec = {
        "recommendation": "D: representation x update-mechanism factorial from random initialization",
        "hypothesis": "direct pattern identity and online bootstrapping may separately alter high-tile generalization",
        "representation": {
            "table": "17 x 16^4 random near-zero FP32 lookup, sum",
            "local": "unchanged 72->16 / 272->64->1",
        },
        "algorithms": {
            "replay": "fixed target/FIFO/Huber Adam as current; table sparse gradient equivalent",
            "online": "one real afterstate transition, immediate online max TD, no replay/target; TD semigradient with declared fixed normalization",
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
            "experience high-tile coverage",
        ],
        "uncertainty": "20000 shared-seed bootstrap plus separate df2 block interval; no board pseudoreplication",
        "memory_estimate": {
            "table_weights_bytes": 4456448,
            "table_online_target_adam_bytes_approx": 17825792,
            "local_weights_bytes": 74820,
            "factorized_candidate_C_4x18x16_plus17x16x64_bytes": 74240,
        },
        "storage_design": "retain full learner snapshots at250 and500 games per cell plus emergency safe-stop snapshot; immutable per-game journals; verify exact recovery in technical gate. Do not inherit25-game full-table snapshot cadence",
        "storage_estimate_bytes": 600000000,
        "cost_estimate": "current local replay anchor ~212s for3000 games; other cells online costs unknown. Conditional envelope 900-1700 research seconds, not a measured guarantee",
        "technical_gate": "first profile 512 frozen transitions, both algorithms and representations, no evaluation seeds; verify scalar reference TD, address bounds, reward/terminal conventions, no trained weights, checkpoint exact resume",
        "start_gate": "conservative measured extrapolation all6000 training+2400 evaluation+replay+reserve <=1750s research and <=6900s whole, RSS<=1GiB artifacts<=2GiB; otherwise HOLD without reducing registered counts",
        "success": "primary shared-seed lower95%>0 with >=2/3 initialization blocks improving; report block t interval separately. Nonpositive/contradictory result or missing high-tile support => HOLD on scaling; do not infer learning limit",
        "status": "design only; no Phase7.23 implementation, training or new seeds executed",
    }
    write_json(ROOT / "phase723-design.json", spec)
    lines = [
        "# Phase 7.22 第一世代・局所特徴型の比較診断",
        "",
        f"基準 `{BASE}`。新規学習0・新規ゲーム評価0。保存9,000学習＋2,800評価のみ再生。",
        "結果を知った後の探索的診断。Phase7.21共通200 seedは診断使用済みとregistration.jsonに台帳化し、将来の未使用確認評価に再利用しない。",
        "[方法と未確認事項](phase722-methods.md) · [具体的な保存盤面](phase722-examples.md) · [実装比較](phase722-implementation.md)",
        "",
        "## 実装・規模",
        "",
        architecture,
        "",
        "第一世代の約59.56倍の表容量、100万追加TD更新、初回到達報酬、移行済み初期値を混同しない。"
        "単に第一世代値を1024で割っても純粋な残り合体得点価値とは一致しないため、クロス方式の価値の良否は数値大小で決めない。",
        "観測最大8192は両方式の指数表現上限内であり、上限クリップだけで今回の差は説明できない。",
        "",
        "## 訪問・経験",
        "",
        "![最大タイル別訪問分布](../artifacts/phase722/visit-distribution.png)",
        "Afterstate全訪問をゲーム単位で順に復元し、全盤面一括展開なし。最大指数別、空き数、合法手数、タイル個数、17パターン頻度・カバー率をexperience.jsonに保存。",
        "| 記録群 | games | Afterstate数 | ≥1024盤面 | ≥2048盤面 | 平均パターンカバー率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, g in exp["groups"].items():
        h = g["max_rank"]
        lines.append(
            f"| {name} | {sum(g['game_max_tiles'].values())} | {sum(h)} | {sum(h[10:])} | {sum(h[11:])} | {np.mean(g['pattern_unique']) / 18**4:.6%} |"
        )
    lines += [
        "",
        "最終FIFOと実際のバッチは全履歴とは別集計。全checkpointでバッファ実体とsampling RNGを一致確認した。"
        "実バッチの盤面を同じサンプリング順で復元し、更新は実行していない。高タイル経験不足は支持し得るが、それだけを性能差の原因とは断定しない。",
        "",
        "| 系統 | 最終FIFO件数/≥1024 | 実TDバッチ件数/≥1024 |",
        "|---|---:|---:|",
    ]
    for c in "abc":
        name = f"phase720-local-{c}"
        a = exp["final_buffers"][name]["max_rank"]
        b = exp["actual_minibatches"][name]["max_rank"]
        lines.append(f"| {c.upper()} | {sum(a)} / {sum(a[10:])} | {sum(b)} / {sum(b[10:])} |")
    lines += [
        "",
        "## 凍結モデル・価値・表現",
        "",
        f"固定層別標本{len(sample)}盤面。由来、系統、学習時点、最大タイル、空き数、合法手数、seed、手番号と全合法手を保存。無条件の全訪問割合ではない。",
        "実測継続得点=最終得点−当該Afterstateを生成した直後の累積得点。即時合体報酬は二重加算しない。"
        "実現方策・乱数に依存し、最適価値・反実仮想行動価値とは扱わない。",
        "学習は1手max TD、保存評価軌跡は2手探索などの方策から得た実現値である。由来別MAEもcomparison.jsonに分離し、他方策の実現継続得点を唯一の正解とはみなさない。",
        "固定標本の最大指数分類は操作前盤面に基づく。行動順位の同点は比較用に方向indexの小さい順であり、第一世代の実ゲームでの同点乱択とは区別する。",
        "| 凍結モデル | 継続MAE | RMSE | bias | Spearman | 飽和率 | 初期重みからL2 | 1/2手不一致 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in models.items():
        if "error" in m:
            e = m["error"]
            lines.append(
                f"| {name} | {e['mae']:.4f} | {e['rmse']:.4f} | {e['bias']:.4f} | {m['continuation_spearman']:.4f} | {m['saturation_abs_gt_099']:.3%} | {m['weight_change_from_initial_l2']:.4f} | {m['one_two_disagreement']:.3%} |"
            )
    lines += [
        "",
        "局所特徴の出力分布、相関、隣接標本パターン間距離、異配置で距離<0.1となる具体例をcomparison.jsonに保存。"
        f"近接例{comparison['near_feature_pair_count']}組。全組合せの衝突率ではない。単一セル指数+1の仮想盤面は技術診断だけに使用し、新規ゲームとして実行していない。",
        "保存TDのHuber loss・TD絶対誤差・予測・target・勾配ノルムは系統×1,000ゲーム区間ごとにexperience.json、"
        "凍結onlineと同期時点targetによる固定標本のTD差はcomparison.jsonに別保存。"
        "TDへの適合、実現継続得点への適合、攻略性能の三つは別物である。",
        f"異なる局所配置の隣接標本対は全12モデル合計{distinct_pairs * 12}対。距離<0.1は{comparison['near_feature_pair_count']}対だった。全配置対の衝突検査ではない。"
        "global-representation.jsonには各モデルの近い異配置5例と64次元全体層の出力・飽和率を保存した。",
        "| モデル | 全体tanh64の強い飽和率 |",
        "|---|---:|",
    ]
    for name, r in representations.items():
        lines.append(f"| {name} | {r['global_saturation_abs_gt_099']:.3%} |")
    lines += [
        "",
        "| 系統/完了ゲーム | 当該1000ゲームのTDバッチ1024件数/全件 | 時点FIFOの1024件数/全件 |",
        "|---|---:|---:|",
    ]
    for name, r in stages.items():
        a, b = r["batch"]["max_rank"], r["buffer"]["max_rank"]
        lines.append(f"| {name} | {sum(a[10:])}/{sum(a)} | {sum(b[10:])}/{sum(b)} |")
    lines += [
        "",
        "![継続価値誤差](../artifacts/phase722/value-errors.png)",
        "",
        "## 同一盤面の行動・費用",
        "",
        "![同一盤面の行動不一致](../artifacts/phase722/action-disagreement.png)",
        "comparison.jsonのactionsには即時報酬、全合法手の1手・2手評価、順位、最良手と次点差を保存。"
        "action-disagreement.jsonは最大指数別に第一世代5モデルのpluralityとの差を記録。第一世代を真の最適方策とは扱わない。",
        "| モデル | encode μs | 価値 μs | 枝生成 μs | 葉評価 μs | 集約 μs | 1手平均/P95 μs | 2手平均/P95 μs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in models.items():
        t = m["timing_ns"]
        cells = [
            f"{t[k]['mean'] / 1000:.2f}"
            for k in ("encode", "value", "branches", "leaf", "aggregate")
        ]
        cells += [f"{t[k]['mean'] / 1000:.2f}/{t[k]['p95'] / 1000:.2f}" for k in ("one", "two")]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        comparison["component_timing_caution"],
        "局所encodeは診断用pattern_ids、第一世代encodeはaddresses。native推論では融合があり、内訳の単純加算や共通診断パイプラインのPython呼出し費用をnative費用とは解釈しない。高速化は行っていない。",
        "",
        "## 系統差・支持範囲と限界",
        "",
        f"学習Afterstate全{diagnosis['training']['visits']:,}件中、1024以上は{diagnosis['training']['ge1024']:,}件、2048以上は{diagnosis['training']['ge2048']:,}件だった。"
        "この観測は高タイルでの経験不足を支持するが、報酬・目標・容量・既学習量が同時に異なる第一世代との差の単独原因は同定しない。",
        f"全12局所凍結モデルの固定標本値が有限であることは{diagnosis['all_local_sample_values_finite']}。有限性だけで正しい価値推定とは判断しない。",
        "1024訪問はA3,526件・B9,151件・C1,270件。実TDバッチではA27,248件・B72,169件・C9,959件。"
        "Bには高タイル経験が多いという関連がある一方、更新回数もA49,400・B50,056・C44,204と異なる。"
        "3,000時点の全体層飽和率はA48.24%・B32.59%・C36.68%。共有局所層の飽和は2.76%・3.78%・2.96%で、共有局所層の全面的な崩壊は今回の標本では支持されない。",
        "指数11〜17の第一層埋込みは全系統・全学習時点で初期値との差0。学習Afterstateにも実バッチにも2048以上がないことと一致する。"
        "ただし共有bias・後段層は変わるため、高タイルでの最終価値が未学習初期値のままという意味ではない。",
        "3,000時点の固定標本TD絶対誤差平均はA0.399・B0.324・C0.358（得点/1024）。"
        "実現継続得点とのbiasは学習由来で約+1.1〜+1.25、局所評価由来で約-3.28〜-3.47、第一世代評価由来で約-16.43〜-16.47。"
        "Bの全体MAEはA/Cと大差がなく、TD適合が良いだけで攻略性能差を説明できない。",
        "Bの2048到達増加はPhase7.21の観測であり、学習訪問・実バッチ・TD・表現指標をA/Cと同じ規則で報告した。"
        "3系統しかなく、結果判明後の比較なのでBの特性を原因として特定できない。Bの選抜・追加学習は行わない。"
        "学習分布と2手評価分布のずれ、未訪問パターン、構造・学習目標・既学習規模の交絡が診断対象。"
        "表現の類似だけで性能差の原因と断定せず、既存7.12のMLP診断を局所型へ自動外挿しない。",
        "2048到達後の生存手数は保存済み初回到達から集計しhigh-tile-survival.jsonに保存。件数が異なる条件付き統計であり、到達しなかったゲームの反実仮想生存を示さない。",
        "",
        "## Phase7.23設計（提案のみ）",
        "",
        "推奨はDの要因分離。Aの配置表＋NN融合は約4.46MBの直接スカラー表から開始すると配置識別を保てるが、"
        "16次元embedding全表では約71.3MB、Adam等でさらに増える。Cの4位置因子化は約74KBで安価だが、現在と同じ加法ボトルネックを残す可能性がある。"
        "Bだけの学習方式変更は容量交絡を分離しないため、まずDで同一初期条件・報酬・予算を揃える。",
        "```json",
        json.dumps(spec, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 費用・保護",
        "",
    ]
    resources = [read(p) for p in ROOT.glob("*-resources.json")]
    total = {
        "baseline": BASE,
        "new_training_games": 0,
        "new_evaluation_games": 0,
        "replayed_training_games": 9000,
        "replayed_evaluation_games": 2800,
        "research_seconds": research_seconds(),
        "phase_seconds": phase_seconds(),
        "artifact_bytes": bytes_used(ROOT, RUN),
        "peak_rss_bytes": max(r["peak_tree_rss_bytes"] for r in resources),
        "tests": 666,
        "protection": read(ROOT / "protection-after.json"),
        "recorded_recovered_failures": [
            p.name for p in ROOT.glob("*-resources.json") if read(p)["returncode"]
        ],
        "push_performed": False,
        "phase723_started": False,
        "stop_after_phase": True,
    }
    assert total["research_seconds"] < 1800 and total["phase_seconds"] < 6900
    assert total["artifact_bytes"] < 2 * 1024**3 and total["peak_rss_bytes"] < 1024**3
    lines += [
        "既存テストのUTF-8/CP932不一致はUTF-8モードで全件再確認。失敗分も時間とログを保存。"
        "666テスト・ruff lint・変更書式・wheel成功。全旧資産の事前事後SHA一致。",
        "```json",
        json.dumps(total, ensure_ascii=False, indent=2),
        "```",
    ]
    report = Path("docs/phase722-report.md")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(ROOT / "completion-audit.json", {**total, "report_sha256": sha(report.read_bytes())})


if __name__ == "__main__":
    main()
