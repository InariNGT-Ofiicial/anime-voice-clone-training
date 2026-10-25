# -*- coding: utf-8 -*-
"""验收：cam++ 声纹 + F0 客观打分（依赖 anime-voice-line-extractor 的 SpeakerEmbedder）

音色验收：用 cam++ 声纹量化「合成音频像不像久留美」。

只看客观相似度，不代替人耳；但能挡住"训崩了但听不出"这种事故。
对照三条线：
  A. 真实样本之间（留一法）—— 同人的上限
  B. 合成 vs 真实质心 —— 本次结果
  C. 合成 vs 最像的真实样本 —— 逐句最好情况
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ANIME = r"D:/WorkData/2026-10-19-03-29-21/anime-lines"
TRAINSET = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_干声_3ep/trainset"
EVAL = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_音色验收"

sys.path.insert(0, ANIME)
from anime_lines import SpeakerEmbedder, find_campp_model  # noqa: E402


def load16k(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr).astype(np.float32)
    return x


def norm(v):
    return v / (np.linalg.norm(v) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=EVAL)
    a = ap.parse_args()

    real = []
    for line in open(os.path.join(TRAINSET, "train.list"), encoding="utf-8"):
        line = line.strip()
        if line:
            real.append(line.split("|", 1)[0])
    real = [p for p in real if os.path.isfile(p)]
    gens = sorted(glob.glob(os.path.join(a.eval_dir, "gen_*.wav")))
    print(f"真实 {len(real)} 条 / 合成 {len(gens)} 条", flush=True)

    emb = SpeakerEmbedder(find_campp_model(), device="cuda")
    E = np.array([norm(e) for e in emb.embed_batch([load16k(p) for p in real])])
    G = np.array([norm(e) for e in emb.embed_batch([load16k(p) for p in gens])])

    # A 同人上限：留一法，每条真实 vs 其余质心
    base = []
    for i in range(len(E)):
        others = np.delete(E, i, axis=0)
        base.append(float(E[i] @ norm(others.mean(0))))
    base = np.array(base)

    # B 合成 vs 真实质心
    cent = norm(E.mean(0))
    sim_cent = np.array([float(g @ cent) for g in G])

    # C 逐句最像的真实样本
    sim_best = (G @ E.T).max(1)

    print("\n=== 声纹余弦相似度 ===")
    for tag, arr in (("A 真实↔真实(留一)", base), ("B 合成↔真实质心", sim_cent), ("C 合成↔最像真实", sim_best)):
        print(f"{tag:18s} 中位 {np.median(arr):.3f}  均值 {arr.mean():.3f}  "
              f"p10 {np.percentile(arr,10):.3f}  p90 {np.percentile(arr,90):.3f}  min {arr.min():.3f}")

    ratio = np.median(sim_cent) / np.median(base)
    print(f"\nB/A 中位比 = {ratio:.3f}   （1.0=与真人样本间无差别；<0.85 说明音色已明显漂移）")

    out = os.path.join(a.eval_dir, "声纹相似度.csv")
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["文件", "vs真实质心", "vs最像真实"])
        for p, b, c in zip(gens, sim_cent, sim_best):
            w.writerow([os.path.basename(p), f"{b:.4f}", f"{c:.4f}"])
    print(f"→ {out}")


if __name__ == "__main__":
    main()
