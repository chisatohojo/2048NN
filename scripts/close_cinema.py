"""Seal the authentic CINEMA delivery after media, quality and asset checks."""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import psutil

from scripts.cinema_guard import BASE, ROOT, RUN, phase_seconds, research_seconds
from scripts.phase70_support import write_json
from scripts.phase613r_store import sha


def read(path):
    return json.loads(Path(path).read_bytes())


def main():
    before = read(ROOT / "protection-before.json")
    after = read(ROOT / "protection-after.json")
    assert before == after and after["unchanged"]
    material = read(ROOT / "material-audit.json")
    assert material["passed"] and material["new_training_games"] == 0
    archive = RUN / "movie.json"
    assert sha(archive.read_bytes()) == material["archive_sha256"]
    for name, digest in material["source_checkpoints_and_models"].items():
        assert sha(Path(name).read_bytes()) == digest, name
    video = read(RUN / "2048-final.audit.json")
    assert video["archive_sha256"] == material["archive_sha256"]
    renderer = Path("src/learning_2048/cinema/static/cinema.js")
    assert video["renderer_sha256"] == sha(renderer.read_bytes())
    assert video["automatic_stop"] and video["goal_reached"] and not video["page_errors"]
    assert video["goal_step"] == 2004 and video["goal_score"] == 46356
    assert video["h264_output"]["verified_by_ffprobe"]
    assert abs(float(video["h264_output"]["probe"]["format"]["duration"]) - 493.77) < 2
    assert any(s["codec_name"] == "aac" for s in video["h264_output"]["probe"]["streams"])
    tests = read(ROOT / "tests-final.json")
    assert tests["baseline_preserved"] and tests["tests"] == 681
    quality = read(ROOT / "quality-handoff.json")
    for proof in (tests, quality):
        for name, digest in proof["source_sha256"].items():
            assert sha(Path(name).read_bytes()) == digest, name
    view = read(ROOT / "view-release/view-audit.json")
    assert view["resolution"] == [1920, 1080] and not view["errors"]
    assert view["untrained_zero_updates"] and view["source_goal_verified"]
    assert view["renderer_sha256"] == video["renderer_sha256"]
    decoded = read(ROOT / "video-output-check.json")
    assert decoded["passed"] and decoded["goal_audio_peak_dbfs"] > -60
    capture_video = next(
        s for s in decoded["native_capture_probe"]["streams"] if s["codec_type"] == "video"
    )
    capture_fps = float(Fraction(capture_video["avg_frame_rate"]))
    recovered = {
        "research-materials",
        "research-codec",
        "research-video",
        "view",
        "view-confirmed",
        "view-final",
        "view-profile",
    }
    resources = {}
    for path in sorted(ROOT.glob("*-resources.json")):
        label = path.name.removesuffix("-resources.json")
        row = read(path)
        if row["returncode"] or row["stop_reason"]:
            assert label in recovered, (label, row)
        resources[label] = row
    for label in ("research-video-final", "view-release", "tests-final", "quality-handoff"):
        assert resources[label]["returncode"] == 0 and resources[label]["stop_reason"] is None
    research, elapsed = research_seconds(), phase_seconds()
    size = sum(p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file())
    assert research < 1800 and elapsed < 6900 and size < 2**31
    prior = read("artifacts/phase735/cost-accounting.json")
    ledger = {k: v for k, v in prior.items() if k != "total"}
    terminal_source = Path("runs/phase735/terminal-proof.json")
    terminal_cost = read(terminal_source)
    for field in ("phase_seconds", "research_seconds", "artifact_bytes"):
        ledger["phase735"][field] = terminal_cost[field]
    ledger["phase735"]["latest_cost_source"] = terminal_source.as_posix()
    ledger["phase735"]["latest_cost_source_sha256"] = sha(terminal_source.read_bytes())
    ledger["cinema_final"] = {
        "research_seconds": research,
        "phase_seconds": elapsed,
        "artifact_bytes": size,
        "recorded_cpu_seconds": material["cpu_seconds"],
        "cpu_scope": (
            "Successful material recovery only; failed attempts, renderer, "
            "encoder and audit CPU unknown"
        ),
        "new_training_games": 0,
        "new_evaluation_games": 0,
        "new_diagnostic_games": 0,
        "pause_seconds": 0,
        "processing_clock_includes_wait_and_preparation": True,
    }
    ledger["total"] = {
        key: sum(row.get(key, 0) or 0 for row in ledger.values())
        for key in ("research_seconds", "phase_seconds", "recorded_cpu_seconds", "artifact_bytes")
    }
    ledger["total"]["cpu_is_recorded_component_lower_bound"] = True
    write_json(ROOT / "cost-accounting.json", ledger)
    report = Path("docs/cinema-final-report.md")
    report.write_text(
        f"""# 2048-Learning-AI FINAL — CINEMA MODE

基準コミット `{BASE}`。新規学習・評価・診断ゲームは各0件。Phase 7.36は開始していない。
既存の15,000学習ゲームの履歴と凍結モデルの攻略記録から、主役系統0を固定した
約8分14秒の作品を作成した。GitHub push・YouTube投稿は実施していない。

## 完成物

- `runs/cinema/2048-final.mp4`：H.264/AAC、1920×1080、CFR60。
- 実描画速度 {video["measured_render_fps"]:.2f}fps。CFR変換の重複フレームと区別する。
- ブラウザーの保存フレーム率は平均{capture_fps:.2f}fps。ネイティブ60fps録画ではない。
- 開始から終了まで自動上映・効果音・録画。JA/EN、任意の権利確認済みBGM、OBS対応。
- 主盤面、独立2系統、実合法手評価、17パターン寄与・アドレス、TD誤差、学習曲線を表示。
- 操作パネル・カーソル非表示、盤面アニメーション、最高得点更新、2048・4096演出。
- [起動・録画手順](cinema-mode.md)。起動は `.venv/Scripts/python -m learning_2048.cinema`。

## 実記録と整合性

未学習の実重みからPhase 7.24→7.26→7.29 A→7.31 Aの継続履歴を使用した。
各系統5,000件全得点から曲線を作成。抜粋は初回ゲームと、各checkpoint直後20件以内の
最高得点ゲームであり、学習順序と省略数を明示する。後期の抜粋は終盤96操作。
内部状態は実checkpointと記録済みTD差から復元し、値・行動・乱数・目標値を照合した。
新しい学習器による更新・ゲーム生成はしていない。表示27クリップの実操作・タイル出現・
得点・最終状態を既存replay検証器で確認。学習中の最大タイルは1024。

最終攻略は更新なしの2手Expectimax。出典は
`{material["goal"]["source"]}`、seed `{material["goal"]["seed"]}`。
2004操作目に実際に4096を生成、得点46,356で停止した。
モデルSHA-256 `{material["goal"]["model_sha256"]}`。
学習5,000ゲーム、TD更新1,499,604回、記録済み累積学習CPU140.984375秒。
最終攻略の成功回を使用した編集作品であり、到達率や代表的平均性能の測定ではない。
N-Tupleをニューラルネットワークとは表示していない。

## 検証と保護

最終ソースで681テスト（旧666＋追加15）成功。ruff lint・変更Python書式・wheel成功。
既存67件の書式指摘は対象ファイルの基準バイト一致を確認し、増加0。
wheel内のCinema Python/HTML/JSをソースとバイト照合した。
1920×1080の実ブラウザー画面で未学習・学習・4096・終了・英語を確認、ページエラー0。
動画は全長録画・自動停止・H.264/AAC・解像度・fpsを確認した。
証拠は `artifacts/cinema/view-release/`、`runs/cinema/2048-final.audit.json`。

旧資産{after["unique_files"]:,}件について事前・事後SHA-256照合一致。
READMEは要求された起動手順を追記した。旧本文全バイトを保存し、その完全な接頭辞一致を
別途確認した。従来研究ソース・モデル・checkpoint・既定AI設定は変更していない。

## 費用・回復した検証失敗

研究処理累積 {research:.2f}秒、全体 {elapsed:.2f}秒（準備180秒を含む）。
新規成果物 {size:,}bytes。休止控除0秒。研究処理上限1800秒・全体6900秒の安全停止枠内。
同じ2論理CPUへのaffinityを使用。CPU計測済みは素材復元{material["cpu_seconds"]:.4f}秒、
他のCPU費用は不明として台帳に保持する。ハッシュ照合・テスト等の壁時計は
各 `*-resources.json` に分離し、並行区間を全体時間へ二重加算していない。
FFmpegのzip・実行ファイル・動画・途中captureも新規容量へ含めた。

初回素材復元のID誤り、codec probe、CSP下の検証API呼び出しを修正し、失敗記録も保存。
初期の画面検証では過大な検証用戻り値のシリアライズによりRSS安全停止が3件発生した。
戻り値を小さい状態要約へ変更し、上限を緩和せず再検証した。
演出追加前の未完録画は65.86秒で明示中断し、費用を累積計上した。
最終録画・最終画面検証・最終テストは安全停止0件。
研究・監査を含めた詳細台帳は `artifacts/cinema/cost-accounting.json`。

## 残課題

60fpsは出力仕様と目標値であり、実描画速度は上記監査値による。GPU・録画環境で変動する。
標準動画はオリジナル合成効果音付き、BGMなし。音源を追加する場合は利用許諾を確認する。
既存記録の抜粋であるため全5,000ゲームを等速上映する作品ではない。
参考動画のページ内容は取得できず、依頼文の構成要素を基に独自UIを制作した。
既存の時間制限付きブラウザーテストは動画変換との競合下で2回タイムアウトした。
変換を45秒停止して再試行し、元の9秒制限を変更せず全14件が通過した。
この待機も累積予算へ計上し、失敗試行も最終テスト記録に保存した。
配布FFmpegはGPLv3、出所・ハッシュ・ライセンスを作業フォルダーに保存した。
次の研究フェーズや新規runは開始せず、この完成処理で停止する。

ローカルコミット・clean確認は `runs/cinema/terminal-proof.json` に確定IDとともに保存する。
""",
        encoding="utf8",
        newline="\n",
    )
    write_json(
        ROOT / "completion-audit.json",
        {
            "status": "COMPLETE",
            "baseline": BASE,
            "old_assets": after,
            "new_training_games": 0,
            "new_evaluation_games": 0,
            "new_diagnostic_games": 0,
            "research_seconds": research,
            "phase_seconds": elapsed,
            "artifact_bytes": size,
            "quality": quality,
            "tests": {k: v for k, v in tests.items() if k != "suites"},
            "report_sha256": sha(report.read_bytes()),
            "resources": resources,
            "video_sha256": sha(Path(video["output"]).read_bytes()),
            "video": video,
            "phase736_started": False,
            "push_performed": False,
            "youtube_posted": False,
            "commit_clean_proof": "runs/cinema/terminal-proof.json",
            "git_head_before_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        },
    )


def terminal():
    """Record commit and clean state outside Git, avoiding a self-referential commit."""
    audit = read(ROOT / "completion-audit.json")
    assert audit["status"] == "COMPLETE"
    assert not subprocess.check_output(["git", "status", "--porcelain"])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert commit != BASE
    for name, digest in audit["quality"]["source_sha256"].items():
        assert sha(Path(name).read_bytes()) == digest
        assert sha(subprocess.check_output(["git", "show", f"{commit}:{name}"])) == digest
    assert sha(Path("docs/cinema-final-report.md").read_bytes()) == audit["report_sha256"]
    ignored = {p.pid for p in [psutil.Process(), *psutil.Process().parents()]}
    active = []
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        if process.pid in ignored:
            continue
        command = " ".join(process.info["cmdline"] or [])
        if "cinema" in command.lower() and process.info["name"].lower() in (
            "python.exe",
            "powershell.exe",
            "ffmpeg.exe",
        ):
            active.append({"pid": process.pid, "command": command})
    assert not active, active
    elapsed = phase_seconds()
    assert elapsed < 6900
    write_json(
        RUN / "terminal-proof.json",
        {
            "commit": commit,
            "git_clean": True,
            "no_cinema_processes": True,
            "source_matches_tested_and_committed_bytes": True,
            "phase_seconds": elapsed,
            "research_seconds": research_seconds(),
            "old_assets": audit["old_assets"],
            "new_games": 0,
            "video_sha256": audit["video_sha256"],
            "push_performed": False,
            "youtube_posted": False,
            "phase736_started": False,
        },
    )
    print(commit)


if __name__ == "__main__":
    terminal() if sys.argv[1:] == ["terminal"] else main()
