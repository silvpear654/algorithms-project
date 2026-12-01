"""보충 실험: 같은 잔차 기준(1e-8)에서 가중치 θ 자체는 얼마나 정확한가.

실험 2와 같은 조건(n=5000, d=200, κ=1e1~1e5, 시드 0~4)에서 세 방법의 해를
SVD 기반 기준해 θ_ref = np.linalg.lstsq(X, y)와 비교한다.
사용법: python src/weight_error.py   (GD 포함 약 2분) → results/weight_error.txt
"""
import os                                              # 경로
import sys                                             # import 경로

import numpy as np                                     # 행렬 연산

sys.path.insert(0, os.path.dirname(__file__))          # src/ import
from data import make_data                             # noqa: E402
from methods import METHODS, rel_residual              # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KAPPAS = [1e1, 1e2, 1e3, 1e4, 1e5]                     # 실험 2와 같은 조건수
SEEDS = [0, 1, 2, 3, 4]                                # 실험 2와 같은 시드

lines = ["## 가중치 상대 오차 ‖θ − θ_ref‖/‖θ_ref‖ (n=5000, d=200, 시드 0~4 중 최댓값)",
         "θ_ref: np.linalg.lstsq (SVD). 상한: κ(A)·(상대 잔차 최댓값)",
         "",
         "| κ | 정규방정식 | GD | CG | CG 상한 κ·잔차 |",
         "|---|---|---|---|---|"]
for kappa in KAPPAS:
    err = {m: [] for m in METHODS}                     # 방법별 시드 오차
    res_cg = []                                        # CG 상대 잔차
    for seed in SEEDS:
        X, y = make_data(5000, 200, kappa, seed)
        ref = np.linalg.lstsq(X, y, rcond=None)[0]     # 기준해 (XᵀX를 만들지 않음)
        for m, fn in METHODS.items():
            kw = {"max_iter": 3 * 10**6} if m == "gd" else {}
            theta, _ = fn(X, y, **kw)
            err[m].append(np.linalg.norm(theta - ref) / np.linalg.norm(ref))
            if m == "cg":
                res_cg.append(rel_residual(X, y, theta))
    row = (f"| {kappa:.0e} | {max(err['normal_eq']):.1e} | {max(err['gd']):.1e} | "
           f"{max(err['cg']):.1e} | {kappa * max(res_cg):.1e} |")
    print(row, flush=True)
    lines.append(row)

with open(os.path.join(ROOT, "results", "weight_error.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("saved → results/weight_error.txt")
