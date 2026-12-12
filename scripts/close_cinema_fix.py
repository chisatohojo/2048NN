"""Seal playback repair evidence without modifying prior completion records."""

import hashlib
import json
import time
from pathlib import Path

ROOT = Path("artifacts/cinema-fix")
RUN = Path("runs/cinema")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    media = read(ROOT / "media-verification.json")
    native = read(ROOT / "old-packet-analysis.json")
    browser = read(ROOT / "browser-player.json")
    windows = read(ROOT / "windows-player.json")
    old_player = read(ROOT / "windows-player-old.json")
    old_browser = read(ROOT / "browser-player-old.json")
    tests = read(ROOT / "tests-final-supplemented.json")
    quality = read(ROOT / "quality-repair-final4.json")
    sync = read(ROOT / "audio-sync.json")
    freezes = read(ROOT / "freeze-reviewed.json")
    assert sync["confirmed"] and freezes["all_intervals_correspond_to_timeline"]
    assert tests["tests"] == 684 and browser["confirmed"]
    for proof in (quality, tests):
        for path, digest in proof["source_sha256"].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    protected = read(ROOT / "protected-inputs.json")
    for path, digest in protected.items():
        assert hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest() == digest
    session = read(ROOT / "session.json")
    research = session["prior_research"] + sum(
        read(p)["seconds"] for p in ROOT.glob("repair-research-*-resources.json")
    )
    elapsed = session["prior_phase"] + 180 + time.time() - session["start"]
    retained = sum(
        p.stat().st_size
        for root in (RUN, ROOT, Path("artifacts/cinema"))
        for p in root.rglob("*")
        if p.is_file()
    )
    assert research < 2700 and elapsed < 6900 and retained < 2**31
    assert media["fixed"]["frames"] == 29627 and media["fixed"]["continuous_60"]
    assert media["fixed"]["decode_returncode"] == 0
    render = read(RUN / "2048-final-fixed.offline.json")
    report = f"""# CINEMA MODE 再生不具合修正

基準 `7ca34b3098ed0bba6382c7dd07ac7876b472dab3`。
修正版は `runs/cinema/2048-final-fixed.mp4`。

## 原因調査

旧収録元VP9/Opusは25,249フレーム、描画カウンターは29,198。
PTS間隔は{native["native"]["min_pts_delta"]:.6f}〜{native["native"]["max_pts_delta"]:.6f}秒。
旧H.264は29,626フレームでPTSは連続、全編デコード成功。
旧変換時に4,649重複・378dropが記録され、60fps化だけでは失われた描画を復元できない。
描画は実時間RAF、収録はMediaRecorderの別時計であり、負荷時に欠落を生じ得る構造だった。
ただし旧MP4そのもののPTS破損や長時間の不正なPTS飛びは検出していない。
停止検出の長い区間はタイトル・モンタージュ・凍結説明・GOAL等の予定演出と対応した。
ユーザー環境の長時間停止を完全に再現・原因確定したとは扱わない。
旧版のWindows Media Player比較結果は confirmed={old_player["confirmed"]}。
Windows版Chromeの同一4地点の比較は旧版 confirmed={old_browser["confirmed"]}、
修正版 confirmed={browser["confirmed"]}。ユーザー環境固有の停止は再現できていない。

## 修正

全29,627フレームを n/60 秒に描画し、canvasの同期JPEG読み出し完了後に、
最大8フレームのバッチでFFmpegへ逐次転送する。負荷による時刻スキップはない。
大量の中間画像は保存せず、中間映像・WAVは保存して監査可能にした。
効果音も同じフレーム番号×800の48kHz時計から元と同じ音階・イベント条件で合成。
ライブ表示・ブラウザーRECORD・OBSは維持。MP4 CLIだけをオフライン方式へ変更した。
学習記録・レイアウト・4096到達の出典は旧版と同じ。新規学習・独立評価・診断ゲーム0件。

## 完成動画の検証

- 1920×1080、H.264、yuv420p、AAC、faststart、60/1 CFR。
- 実フレーム数29,627、時間493.783333秒、全フレームデコード成功。
- 提示順PTSの全間隔は1/60秒（小数表示丸め許容2µs）、欠落なし。
- A/V時間差 {media["audio_video_duration_difference"]:.6f}秒。
- 4096場面の復号AACと元PCMの比較はずれ0サンプル、相関{sync["correlation"]:.8f}。
- 固定時刻の全フレームを提出し、実デコード数も一致。音声イベントは整数フレームに登録。
- 完成MP4の冒頭・中盤・4096・終了をPNG抽出して確認。
- Windows版Chromeの動画プレイヤーで4地点シークと再生進行を確認。
- Windows Media Player COMエンジン confirmed={windows["confirmed"]}。
- 全編停止検出の結果を予定演出と比較。プレイヤーで8分間連続視聴したとは主張しない。
- 検出60区間は全て予定演出・ホールドに対応。最終攻略冒頭の1秒も意図した静止。

中間JPEGは有損圧縮。エンコードの60fps表示だけを検証根拠にはしていない。
JPEG由来の全範囲yuvj420pを検出し、全生成フレームを保持した色範囲の正規化により
限定範囲yuv420pへ変換した。これは失われた映像を重複フレームで補う処理ではない。
索引未確定の中断一時ファイルは、容量上限維持のためハッシュ・容量を記録後に削除した。
旧動画・上映データ・モデル32ファイルの事前／事後SHA-256一致。
研究資産全742,772件の再ハッシュは今回未実施。旧研究コードの変更はない。

## 品質・予算

全684テスト通過後、色範囲引数を修正したoffline.pyに対する関連3件を再実施して通過。
最終ソースでruff lint、変更Python書式、wheel成功。既存書式指摘67件を維持。
研究処理累積{research:.3f}秒（旧{session["prior_research"]:.3f}秒を含む）。
全体累積{elapsed:.3f}秒（修正前{session["prior_phase"]:.3f}秒、初期確認180秒を加算）。
新規／前回成果物の保持容量{retained:,}bytes。休止期間は別セッション境界で分離し、
前回の確定費用を引き継いだ。CPU未計測区間は不明のままとする。
最初の旧動画デコード・停止検出プローブは資源監視の外で実行したため、そのピークCPU/RSSは未確認。
以降の生成・品質検証は監視下で実行。生成途中にCPU配置を[0,1]から[0,2]へ変更し、
同時使用論理CPU数2を維持した。最終生成は[2,4]を使用。変更記録を保存。
初回生成は前回分を合算した30分上限で安全停止した。ユーザーの明示承認により
合算研究処理上限を45分へ延長し、他の上限を変更せず再生成した。

起動 `.venv/Scripts/python -m learning_2048.cinema`。
動画生成 `.venv/Scripts/python -m learning_2048.cinema --export runs/cinema/new-film.mp4`。
出力先は新規ファイルを指定する。ブラウザーRECORDは従来のライブ収録。
旧MP4の上書き、push、YouTube投稿はしていない。
"""
    Path("docs/cinema-playback-fix.md").write_text(report, encoding="utf8")
    audit = {
        "status": "COMPLETE",
        "media": media,
        "browser": browser,
        "windows": windows,
        "research_seconds": research,
        "phase_seconds": elapsed,
        "retained_bytes": retained,
        "protected_inputs": protected,
        "frames": render["frames"],
        "quality": quality,
        "new_games": 0,
        "push": False,
    }
    (ROOT / "completion-audit.json").open("x", encoding="utf8").write(json.dumps(audit, indent=2))
    print(json.dumps({k: audit[k] for k in ("status", "research_seconds", "phase_seconds")}))


if __name__ == "__main__":
    main()
