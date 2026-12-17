"""../imitation_learning_findings.md の図を作る。数値は docs/sweep_experiments.md から写す。依存なし。

    python3 docs/report/imitation_learning_findings/assets/make_findings_figures.py
"""
import math
import os

ACT, VLA, FROZEN, OTHER = "#257de0", "#f47230", "#00b894", "#898781"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#191919", "#52514e", "#77756f", "#e6e5e0", "#c3c2b7", "#ffffff"
FONT = "font-family='Noto Sans CJK JP, Hiragino Sans, Yu Gothic, sans-serif'"


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def text(x, y, s, size=12, fill=INK, anchor="start", weight="normal"):
    return f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{fill}' text-anchor='{anchor}' font-weight='{weight}'>{s}</text>"


def frame(w, h, title, y, left, right):
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}' {FONT}>",
           f"<rect width='{w}' height='{h}' fill='{SURFACE}'/>", text(left, 24, title, 14, INK, weight="bold")]
    for v in (0, 25, 50, 75, 100):
        out.append(f"<line x1='{left}' x2='{w - right}' y1='{y(v):.1f}' y2='{y(v):.1f}' stroke='{AXIS if v == 0 else GRID}'/>")
        out.append(text(left - 8, y(v) + 4, f"{v}%", 11, MUTED, "end"))
    return out


def save(name, out):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), "w") as f:
        f.write("\n".join(out + ["</svg>"]) + "\n")


# 図 1: 学習データにない条件での成功 (障害物のタスク、90 秒以内、各 100 ラウンド)
COND = [("通常", 78, 89), ("照明・床の色", 78, 78), ("暗い床", 58, 33), ("白い箱", 74, 61), ("大きい箱", 79, 85), ("散らばったゴミ", 57, 55)]
W, H, L, R, T, B = 760, 350, 52, 16, 70, 46
y = lambda v: T + (H - T - B) * (1 - v / 100)  # noqa: E731
out = frame(W, H, "学習データにない条件での成功率（90 秒以内、各 100 ラウンド）", y, L, R)
for x, c, n in ((L, ACT, "ACT"), (L + 70, VLA, "SmolVLA（凍結を外して学習）")):
    out += [f"<rect x='{x}' y='38' width='12' height='12' rx='2' fill='{c}'/>", text(x + 18, 49, n, 12, INK2)]
out.append(text(W - R, 49, "縦の線は 95% 信頼区間", 11, MUTED, "end"))
slot, bw = (W - L - R) / len(COND), 34
for i, (name, a, v) in enumerate(COND):
    cx = L + slot * (i + 0.5)
    for x0, k, c in ((cx - bw - 1, a, ACT), (cx + 1, v, VLA)):
        top, base = y(k), y(0)
        out.append(f"<path d='M{x0:.1f},{base:.1f} V{top + 4:.1f} q0,-4 4,-4 h{bw - 8} q4,0 4,4 V{base:.1f} Z' fill='{c}'/>")
        lo, hi = (100 * q for q in wilson(k, 100))
        out.append(f"<line x1='{x0 + bw / 2:.1f}' x2='{x0 + bw / 2:.1f}' y1='{y(lo):.1f}' y2='{y(hi):.1f}' stroke='{INK}' stroke-width='1.5'/>")
        out.append(text(x0 + bw / 2, y(hi) - 5, str(k), 12, INK, "middle", "bold"))
    out.append(text(cx, H - B + 20, name, 12, INK, "middle"))
save("findings_generalization.svg", out)

# 図 2: 学習時間と成功 (障害物のタスク、確認用 20261111、90 秒以内)
SERIES = [  # 名前, 色, [(時間, 成功 %, エポック)], 名前の位置のずれ
    ("ACT（ローカル）", ACT, [(2.4, 77, 3), (4.9, 83, 6), (7.3, 88, 9)], (-8, -16, "end")),
    ("SmolVLA、凍結を外す（A100）", VLA, [(8.5, 85, 3), (17, 89, 6)], (0, -16, "end")),
    ("SmolVLA、凍結したまま（A100）", FROZEN, [(4.9, 58, 3), (9.7, 69, 6), (14.6, 71, 9)], (0, -16, "middle")),
    ("Diffusion Policy（ローカル、手本 200 本）", OTHER, [(5.8, 60, 0)], (0, 24, "start")),
]
W, H, L, R, T, B = 760, 380, 52, 24, 46, 52
x = lambda h: L + (W - L - R) * h / 18  # noqa: E731
y = lambda v: T + (H - T - B) * (1 - v / 100)  # noqa: E731
out = frame(W, H, "学習時間と成功率（障害物のタスク、90 秒以内）", y, L, R)
for h in range(0, 19, 3):
    out.append(text(x(h), H - B + 18, str(h), 11, MUTED, "middle"))
out.append(text((L + W - R) / 2, H - 10, "学習にかかった時間（時間）。点の下の数字はエポック数", 12, INK2, "middle"))
for name, c, pts, (dx, dy, anchor) in SERIES:
    if len(pts) > 1:
        out.append(f"<polyline points='{' '.join(f'{x(h):.1f},{y(v):.1f}' for h, v, _ in pts)}' fill='none' stroke='{c}' stroke-width='2'/>")
    for h, v, e in pts:
        out.append(f"<circle cx='{x(h):.1f}' cy='{y(v):.1f}' r='5' fill='{c}' stroke='{SURFACE}' stroke-width='2'/>")
        if e:
            out.append(text(x(h), y(v) + 19, str(e), 11, MUTED, "middle"))
    h, v, _ = pts[-1]
    out.append(text(x(h) + dx, y(v) + dy, name, 12, INK, anchor))
save("findings_training_time.svg", out)
