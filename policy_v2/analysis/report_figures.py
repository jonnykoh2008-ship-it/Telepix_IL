"""Report figures: success by policy, and start positions with outcomes.

    python -m policy_v2.analysis.report_figures
"""
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("docs/results/report")
ACT = Path("docs/results/review/v2/act")
UP, LY = "#257de0", "#f47230"
INK, MUTED = "#1f1f1f", "#8a8a8a"
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9})


def success(f):
    r = list(csv.DictReader(open(ACT / f)))
    return {p: sum(x["outcome"] == "success" for x in r if x["pose"] == p) for p in ("upright", "lying")}, r


def fig_success():
    rows = [("원본 ACT\nv1 월드", "act_v1_c2.csv"), ("원본 ACT\nv2 월드", "act_v2_c2.csv"),
            ("재학습 1\n삽입 보정", "act_v2_retrained_c2.csv"), ("재학습 2\n보정 분할", "act_v2_retrained2_c2.csv"),
            ("최종\n모서리 보강", "act_v2_final.csv")]
    fig, a = plt.subplots(figsize=(7.6, 3.4))
    x = np.arange(len(rows))
    for k, (pose, col, lab) in enumerate((("upright", UP, "기립"), ("lying", LY, "수평"))):
        v = [success(f)[0][pose] for _, f in rows]
        b = a.bar(x + (k - 0.5) * 0.36, v, 0.34, color=col, label=lab)
        for bb, n in zip(b, v):
            a.text(bb.get_x() + bb.get_width() / 2, n + 0.8, str(n), ha="center", fontsize=8, color=INK)
    a.set_xticks(x, [r[0] for r in rows])
    a.set_ylim(0, 58); a.set_ylabel("성공 / 50 (검증 위치)")
    a.axvline(0.5, ymax=0.92, color=MUTED, lw=0.8, ls=":")
    a.text(0.58, 55.5, "← v1 월드 | v2 월드 →", fontsize=8, color=MUTED, ha="center")
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e6e6e6", lw=0.8); a.set_axisbelow(True)
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    a.set_title("정책별 성공률 (새 성공 기준, 자세별 50회)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "success_by_policy.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_positions():
    split = list(csv.DictReader(open("docs/results/double_split.csv")))
    tr = np.array([[float(r["x_m"]), float(r["y_m"])] for r in split if r["split"] == "train"]) * 1000
    cor = np.array([[float(r["x_m"]), float(r["y_m"])] for r in csv.DictReader(open("policy_v2/corner_seeds.csv"))]) * 1000
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 4.0), sharey=True)
    for a, (f, title, add) in zip(ax, (("act_v2_retrained2_c2.csv", "보강 전 (학습 200곳)", False),
                                        ("act_v2_final.csv", "모서리 보강 후 (학습 240곳)", True))):
        _, r = success(f)
        a.add_patch(plt.Rectangle((570, -130), 60, 60, fill=False, ec=MUTED, lw=0.8, ls="--"))
        a.scatter(tr[:, 0], tr[:, 1], s=9, color="#c9c9c9", label="학습 위치", zorder=1)
        if add:
            a.scatter(cor[:, 0], cor[:, 1], s=12, color="#6b6b6b", marker="s", label="추가 학습 위치(모서리)", zorder=2)
        val = {}
        for x in r:
            val.setdefault((float(x["x_mm"]), float(x["y_mm"])), []).append((x["pose"], x["outcome"] == "success"))
        for (px, py), res in val.items():
            fail_up = any(p == "upright" and not ok for p, ok in res); fail_ly = any(p == "lying" and not ok for p, ok in res)
            if fail_up or fail_ly:
                a.scatter(px, py, s=46, facecolor="white", edgecolor=UP if fail_up else LY, lw=1.6, zorder=4)
            else:
                a.scatter(px, py, s=16, color=INK, zorder=3)
        a.set_title(title, loc="left", fontsize=10); a.set_aspect("equal")
        a.set_xlim(562, 638); a.set_ylim(-138, -62); a.set_xlabel("초기 x (mm)")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("초기 y (mm)")
    h = [plt.Line2D([], [], ls="", marker="o", ms=4, color="#c9c9c9", label="학습 위치"),
         plt.Line2D([], [], ls="", marker="s", ms=4, color="#6b6b6b", label="추가 학습 위치"),
         plt.Line2D([], [], ls="", marker="o", ms=4, color=INK, label="검증 위치: 두 자세 성공"),
         plt.Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=UP, mew=1.6, label="검증 위치: 기립 실패"),
         plt.Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=LY, mew=1.6, label="검증 위치: 수평 실패"),
         plt.Line2D([], [], ls="--", color=MUTED, lw=0.8, label="평가 범위 ±30 mm")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(OUT / "start_positions.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_success(); fig_positions(); print(OUT)
