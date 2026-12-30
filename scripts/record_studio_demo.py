"""
Live Playwright E2E Walkthrough Recorder for FraudGraph Risk Agent Studio.

Connects to the live Gradio Studio (default http://127.0.0.1:7860/?__theme=dark),
executes all 4 Agents live with real clicks/slider updates/DeepSeek AI calls,
trims dead spinner wait intervals via ffmpeg, and exports:
  - docs/demo_walkthrough.mp4   (1280x720 H.264, < 8MB)
  - docs/demo_walkthrough.webp  (960x540 animated WebP, < 8MB, inline GitHub README playback)
  - docs/studio_tab{1..4}_*.png (high-res verification frames)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


BANNER_JS = """
(text) => {
  let el = document.getElementById('fg-demo-ribbon');
  if (!el) {
    el = document.createElement('div');
    el.id = 'fg-demo-ribbon';
    Object.assign(el.style, {
      position: 'fixed',
      bottom: '18px',
      left: '50%',
      transform: 'translateX(-50%)',
      background: 'rgba(9, 13, 22, 0.94)',
      border: '1.5px solid #38bdf8',
      boxShadow: '0 8px 30px rgba(0,0,0,0.65)',
      color: '#f8fafc',
      padding: '10px 24px',
      borderRadius: '999px',
      fontSize: '16px',
      fontWeight: '700',
      letterSpacing: '0.2px',
      zIndex: '999999',
      pointerEvents: 'none',
      whiteSpace: 'nowrap',
      fontFamily: 'system-ui, -apple-system, "Noto Sans CJK SC", sans-serif',
    });
    document.body.appendChild(el);
  }
  el.textContent = text;
}
"""


def wait_for_text(page, needle: str, timeout_s: float = 90.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            body_txt = page.locator("body").inner_text(timeout=3000)
            if needle in body_txt:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def record_walkthrough(url: str, project_dir: Path) -> dict[str, str]:
    from playwright.sync_api import sync_playwright

    docs_dir = project_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="fg_studio_rec_"))
    keep_segments: list[tuple[float, float]] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            record_video_dir=str(tmp_dir),
            record_video_size={"width": 1280, "height": 720},
            color_scheme="dark",
        )
        page = context.new_page()
        rec_t0 = time.monotonic()

        def t_now() -> float:
            return max(0.0, time.monotonic() - rec_t0)

        def set_banner(msg: str) -> None:
            page.evaluate(BANNER_JS, msg)

        def mark_hold(seconds: float) -> None:
            s0 = t_now()
            time.sleep(seconds)
            s1 = t_now()
            keep_segments.append((s0, s1))

        # 0. Open Studio & Load 20K IEEE-CIS slice into DuckDB
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_selector("button:has-text('载入内置数据入库 DuckDB')", timeout=30000)
        set_banner("Step 0/4 · FraudGraph Risk Agent Studio — 载入 20,000 行 IEEE-CIS 入库 DuckDB")
        s0 = t_now()
        time.sleep(1.5)
        page.get_by_role("button", name="📥 载入内置数据入库 DuckDB").click()
        keep_segments.append((s0, t_now() + 0.8))

        assert wait_for_text(page, "已入库 DuckDB", timeout_s=60.0), "Data load did not complete"
        mark_hold(2.4)

        # 1. Tab 1: SQL Data & WikiRAG
        set_banner("Step 1/4 · Agent 1: 自然语言 SQL 取数 · 只读护栏 · 自动可视化 · 沉淀 WikiRAG")
        s0 = t_now()
        page.get_by_role("button", name="🔥 高危邮箱欺诈率与资损").click()
        time.sleep(0.8)
        page.get_by_role("button", name="▶ 生成并执行 SQL + 自动画图").click()
        keep_segments.append((s0, t_now() + 0.5))

        assert wait_for_text(page, "Passed read-only SQL whitelist check", timeout_s=45.0), "SQL did not finish"
        time.sleep(1.0)
        page.screenshot(path=str(docs_dir / "studio_tab1_sql.png"))
        mark_hold(3.2)

        # Save to WikiRAG
        s0 = t_now()
        page.get_by_label("口径/指标名称").fill("高危邮箱域欺诈敞口口径")
        page.get_by_role("button", name="💾 沉淀本次口径与 SQL 到 WikiRAG").click()
        assert wait_for_text(page, "已沉淀至 WikiRAG", timeout_s=30.0)
        time.sleep(1.8)
        keep_segments.append((s0, t_now()))

        # 2. Tab 2: 5-Method Binning (TGI/IV/WOE) + Louvain Graph + Excel + AI
        page.get_by_role("tab", name="② 5法分箱 (TGI/IV/WOE) & 图谱").click()
        time.sleep(0.8)
        set_banner("Step 2/4 · Agent 2: 5法分箱 (OptBinning/卡方/等频/等距/决策树) · TGI/IV/WOE · 图谱 · Excel")
        s0 = t_now()
        page.get_by_role("button", name="▶ 运行分箱与 TGI / IV / WOE 挖掘").click()
        keep_segments.append((s0, t_now() + 0.6))

        assert wait_for_text(page, "分箱与 TGI/IV/WOE 计算", timeout_s=60.0), "Binning did not finish"
        time.sleep(1.0)
        page.screenshot(path=str(docs_dir / "studio_tab2_binning.png"))
        mark_hold(3.5)

        # Scroll down, run Louvain graph mining + Export Excel + AI Risk Read
        page.mouse.wheel(0, 520)
        time.sleep(0.6)
        s0 = t_now()
        page.get_by_role("button", name="🕸️ 运行异构图谱人群关联").click()
        keep_segments.append((s0, t_now() + 0.5))
        assert wait_for_text(page, "Louvain 社区人群挖掘", timeout_s=60.0), "Graph mining did not finish"

        s0 = t_now()
        page.get_by_role("button", name="📥 导出 3-Sheet Excel 挖掘报告 (.xlsx)").click()
        assert wait_for_text(page, "已生成 3-Sheet Excel", timeout_s=30.0)
        page.get_by_role("button", name="🤖 AI 解读潜在风险").click()
        keep_segments.append((s0, t_now() + 0.5))
        wait_for_text(page, "风险", timeout_s=45.0)
        time.sleep(4.0)
        page.mouse.wheel(0, 420)
        mark_hold(3.2)

        # 3. Tab 3: Multi-Model Training SOP + Live Threshold Slider
        page.evaluate("window.scrollTo(0, 0)")
        page.get_by_role("tab", name="③ 模型训练 SOP & 阈值调优").click()
        time.sleep(0.8)
        set_banner("Step 3/4 · Agent 3: 标准化建模 SOP (LR/XGB/LGB) · OOT 排行榜 · 实时阈值 ROI 与 ROC/PR")
        s0 = t_now()
        page.get_by_role("button", name="▶ 启动建模 SOP 训练与评估").click()
        keep_segments.append((s0, t_now() + 0.8))

        assert wait_for_text(page, "实时阈值评估", timeout_s=120.0), "Modeling SOP did not finish"
        time.sleep(1.5)
        page.screenshot(path=str(docs_dir / "studio_tab3_modeling.png"))
        mark_hold(3.8)

        # Live threshold slider change to demonstrate real-time ROC/PR + $ Saved update
        page.mouse.wheel(0, 320)
        time.sleep(0.5)
        s0 = t_now()
        slider = page.locator("input[type='range']").last
        slider.evaluate("el => { el.value = '0.20'; el.dispatchEvent(new Event('input', {bubbles:true})); }")
        time.sleep(2.4)
        slider.evaluate("el => { el.value = '0.45'; el.dispatchEvent(new Event('input', {bubbles:true})); }")
        time.sleep(2.8)
        keep_segments.append((s0, t_now()))

        # 4. Tab 4: Heterogeneous Graph Trace + Critic + Policy + HITL Writeback
        page.evaluate("window.scrollTo(0, 0)")
        page.get_by_role("tab", name="④ 图谱溯源 · Critic · HITL").click()
        time.sleep(0.8)
        set_banner("Step 4/4 · Agent 4: 2-3 跳异构知识图谱 · 正方 vs Critic 反方质询 · YAML/DSL · HITL 回写")
        s0 = t_now()
        page.get_by_role("button", name="▶ 启动多智能体图谱溯源与 Critic 质询").click()
        keep_segments.append((s0, t_now() + 0.6))

        assert wait_for_text(page, "正方风险指控 vs Critic 反方质询", timeout_s=60.0), "Investigation did not finish"
        time.sleep(1.2)
        page.screenshot(path=str(docs_dir / "studio_tab4_forensics.png"))
        mark_hold(4.0)

        # Scroll down to show Critic + Harness SHA-256 + YAML/DSL + click HITL 2-hop writeback
        s0 = t_now()
        page.mouse.wheel(0, 480)
        time.sleep(2.5)
        page.evaluate("window.scrollTo(0, 0)")
        time.sleep(0.4)
        page.get_by_role("button", name="🚫 确认欺诈 & 2 跳风险回写").click()
        assert wait_for_text(page, "完成 2 跳图谱风险回写", timeout_s=30.0)
        time.sleep(3.2)
        keep_segments.append((s0, t_now()))

        video_path = Path(page.video.path())
        context.close()
        browser.close()

    # Merge overlapping or near-adjacent segments
    merged: list[tuple[float, float]] = []
    for a, b in sorted(keep_segments):
        if b - a < 0.2:
            continue
        if merged and a <= merged[-1][1] + 0.35:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    mp4_out = docs_dir / "demo_walkthrough.mp4"
    webp_out = docs_dir / "demo_walkthrough.webp"

    # Build ffmpeg filter_complex to trim and concat smooth live segments
    parts = []
    concat_inputs = []
    for idx, (st, en) in enumerate(merged):
        parts.append(f"[0:v]trim=start={st:.2f}:end={en:.2f},setpts=PTS-STARTPTS[v{idx}]")
        concat_inputs.append(f"[v{idx}]")
    fc = ";".join(parts) + f";{''.join(concat_inputs)}concat=n={len(merged)}:v=1:a=0[outv]"

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-filter_complex", fc, "-map", "[outv]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "24",
            "-pix_fmt", "yuv420p", "-r", "24", "-movflags", "+faststart",
            str(mp4_out),
        ],
        check=True,
    )

    # Generate inline GitHub README animated WebP (< 8MB)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(mp4_out),
            "-vf", "fps=6,scale=960:-1:flags=lanczos",
            "-c:v", "libwebp", "-lossless", "0", "-compression_level", "5",
            "-q:v", "65", "-loop", "0", "-an",
            str(webp_out),
        ],
        check=True,
    )

    # If WebP exceeds 7.5MB, re-encode slightly more compactly
    if webp_out.stat().st_size > 7_500_000:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(mp4_out),
                "-vf", "fps=4,scale=840:-1:flags=lanczos",
                "-c:v", "libwebp", "-lossless", "0", "-compression_level", "6",
                "-q:v", "55", "-loop", "0", "-an",
                str(webp_out),
            ],
            check=True,
        )

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {
        "mp4": str(mp4_out),
        "mp4_mb": f"{mp4_out.stat().st_size / 1_048_576:.2f} MB",
        "webp": str(webp_out),
        "webp_mb": f"{webp_out.stat().st_size / 1_048_576:.2f} MB",
        "segments": str(len(merged)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:7860/?__theme=dark")
    parser.add_argument("--project-dir", default="/content/drive/MyDrive/FraudGraph-Risk-Agent")
    args = parser.parse_args()
    res = record_walkthrough(args.url, Path(args.project_dir))
    print("RECORDING_DONE:", res)


if __name__ == "__main__":
    main()
