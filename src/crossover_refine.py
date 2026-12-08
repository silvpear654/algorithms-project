"""보충 측정: 교차점 근처(d = 4000~6000)에서 정규방정식과 CG의 시간을 더 정밀하게 잰다.

본 실험(실험 5)은 시드마다 한 번씩, 고정된 순서로 쟀다. 여기서는 같은 입력(시드 0)에서
워밍업 1회 후 7번씩 재고, 실행 순서를 번갈아 바꿔(NE→CG, CG→NE) 순서 효과를 없앤다.
사용법: python src/crossover_refine.py   (약 2분) → results/crossover_refine.txt
"""
import os                                              # 경로
import sys                                             # import 경로
import time                                            # 시간 측정

import numpy as np                                     # 행렬 연산

sys.path.insert(0, os.path.dirname(__file__))          # src/ import
from data import make_data                             # noqa: E402
from methods import conjugate_gradient, normal_eq, rel_residual  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N, KAPPA, SEED, REPS = 10_000, 100, 0, 7
DS = [4000, 4500, 5000, 5500, 6000]


def timed(fn, X, y):                                   # 한 번 실행 시간 [s]
    t0 = time.perf_counter()
    theta, _ = fn(X, y)
    return time.perf_counter() - t0, theta


lines = [f"## 교차점 근처 반복 측정 (n={N}, κ={KAPPA}, 시드 {SEED}, 워밍업 1회 + {REPS}회, 실행 순서 교대)",
         "",
         "| d | 정규방정식 중앙값 [ms] (최소~최대) | CG 중앙값 [ms] (최소~최대) | NE/CG (중앙값) | 7회 중 CG가 빠른 횟수 |",
         "|---|---|---|---|---|"]
ratios = []
for d in DS:
    X, y = make_data(N, d, KAPPA, SEED)
    timed(normal_eq, X, y); timed(conjugate_gradient, X, y)   # 워밍업
    t_ne, t_cg = [], []
    for rep in range(REPS):
        order = [normal_eq, conjugate_gradient] if rep % 2 == 0 else [conjugate_gradient, normal_eq]
        for fn in order:
            t, theta = timed(fn, X, y)
            assert rel_residual(X, y, theta) <= 1e-8        # 같은 품질 기준
            (t_ne if fn is normal_eq else t_cg).append(t)
    t_ne, t_cg = np.array(t_ne) * 1e3, np.array(t_cg) * 1e3
    r = np.median(t_ne) / np.median(t_cg)
    wins = int(np.sum(t_cg < t_ne))                    # 같은 반복 번호끼리 비교
    ratios.append((d, r))
    row = (f"| {d} | {np.median(t_ne):.0f} ({t_ne.min():.0f}~{t_ne.max():.0f}) | "
           f"{np.median(t_cg):.0f} ({t_cg.min():.0f}~{t_cg.max():.0f}) | {r:.2f} | {wins}/{REPS} |")
    print(row, flush=True)
    lines.append(row)
    del X, y

for (d0, r0), (d1, r1) in zip(ratios, ratios[1:]):     # 시간비가 1을 넘는 구간에서 로그 보간
    if r0 < 1 <= r1:
        dx = 10 ** (np.log10(d0) + (np.log10(d1) - np.log10(d0)) * (0 - np.log10(r0)) / (np.log10(r1) - np.log10(r0)))
        lines += ["", f"- 중앙값 시간비가 1이 되는 d (로그 보간): 약 {dx:.0f} (구간 {d0}~{d1})"]

with open(os.path.join(ROOT, "results", "crossover_refine.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines[-1:]))
print("saved → results/crossover_refine.txt")
