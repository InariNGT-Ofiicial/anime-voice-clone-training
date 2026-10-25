# -*- coding: utf-8 -*-
"""单句原样呈现：模型输出是什么就给什么，不裁剪、不拼接、不归一化。

之前的做法错在把每句剪首尾、加静音、拼成一整段、再统一压峰值——
每一道都动了原始波形，听感失真还说不清是谁造成的。
这里只做一件事：高频搁架去气声，**时间轴一个采样都不动**。

输出：
  lines_raw/<key>.wav    模型原始输出（原封不动，直接从 _parts 复制）
  lines_eq/<key>.wav     同一段，仅做 4kHz 以上 −6dB 搁架
"""
import glob
import json
import os
import shutil

import numpy as np
import pyworld as pw
import soundfile as sf

SR = 32000
OUT = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语录复刻"
PARTS = os.path.join(OUT, "_parts")
RAW = os.path.join(OUT, "lines_raw")
EQ = os.path.join(OUT, "lines_eq")


def hf_shelf(x, sr, f_at=4000.0, gdb=-6.0, gdb_mid=-2.0):
    """1kHz 以下不动，1–4k 渐降到 gdb_mid，4–8k 降到 gdb。只改幅度谱，不改相位/长度。"""
    X = np.fft.rfft(x)
    fr = np.fft.rfftfreq(len(x), 1.0 / sr)
    g = np.ones_like(fr)
    m1 = (fr > 1000) & (fr <= f_at)
    g[m1] = np.linspace(1.0, 10 ** (gdb_mid / 20), m1.sum())
    m2 = (fr > f_at) & (fr <= 8000)
    g[m2] = np.linspace(10 ** (gdb_mid / 20), 10 ** (gdb / 20), m2.sum())
    g[fr > 8000] = 10 ** (gdb / 20)
    return np.fft.irfft(X * g, n=len(x))


def breath(y):
    x = np.asarray(y, dtype=np.float64)
    f0, t = pw.dio(x, SR, frame_period=5.0)
    f0 = pw.stonemask(x, f0, t, SR)
    sp = pw.cheaptrick(x, f0, t, SR)
    ap = pw.d4c(x, f0, t, SR)
    v = f0 > 0
    if v.sum() < 10:
        return 0.0, 0.0, 0.0
    freqs = np.linspace(0, SR / 2, sp.shape[1])
    P = sp[v].mean(0)
    hi = (freqs > 4000) & (freqs < 8000)
    m = (freqs > 300) & (freqs < 6000)
    sl = np.polyfit(np.log2(np.maximum(freqs[m], 1)), 10 * np.log10(np.maximum(P[m], 1e-12)), 1)[0]
    return float(ap[v].mean()), float(P[hi].sum() / P.sum() * 100), float(sl)


def core_dur(x, sr, th_ratio=0.008):
    """掐掉首尾静音后的有效时长（与 quote_clone.py 同一口径）"""
    e = np.abs(x)
    if e.size == 0:
        return 0.0
    idx = np.where(e > max(e.max() * th_ratio, 1e-4))[0]
    return (idx[-1] - idx[0]) / sr if idx.size > 2 else 0.0


def main():
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(EQ, exist_ok=True)

    # 每句原文：从 quotes.json 取（lines_zh / lines_ja 与 _parts 的 01..NN 一一对应）
    txt = {}
    for m in json.load(open(os.path.join(OUT, "quotes.json"), encoding="utf-8")):
        src = m["lines_zh"] if m["lang"] == "zh" else m["lines_ja"]
        for i, ln in enumerate(src, 1):
            txt[(m["id"], m["lang"], i)] = ln

    # seed：_cps_*.json 里 idx 是 **0 基**（enum),文件名是 1 基，别再错位
    # 注意 quote_clone.py 每批都覆盖写，dingxie 的 seed 记录已丢,只有 lidaxiao 有
    cps = {}
    for f in glob.glob(os.path.join(OUT, "_cps_*.json")):
        for r in json.load(open(f, encoding="utf-8")):
            cps[(r["qid"], os.path.basename(f)[5:-5], r["idx"] + 1)] = r

    rows = []
    for p in sorted(glob.glob(os.path.join(PARTS, "*.wav"))):
        name = os.path.basename(p)
        lang, qid, idx = name[:-4].split("_")
        key = f"{qid}_{lang}_{idx}"
        dst_raw = os.path.join(RAW, key + ".wav")
        shutil.copy2(p, dst_raw)                       # 原封不动

        x, sr = sf.read(p, dtype="float32", always_2d=True)
        mono = x.mean(1)
        z = hf_shelf(mono.astype(np.float64), sr)
        dst_eq = os.path.join(EQ, key + ".wav")
        sf.write(dst_eq, z.astype(np.float32), sr)     # 不做峰值归一，不裁剪

        b0 = breath(mono)
        b1 = breath(z)
        t = txt.get((qid, lang, int(idx)), "")
        info = cps.get((qid, lang, int(idx)), {})
        cd = core_dur(mono, sr)
        rate = round(len(t) / max(cd, 1e-6), 2) if t else None
        rows.append(dict(key=key, qid=qid, lang=lang, idx=int(idx),
                         dur=round(len(mono) / sr, 2),
                         core=round(cd, 2),
                         peak=round(float(np.max(np.abs(mono))), 3),
                         seed=info.get("seed"), cps=rate,
                         text=t,
                         b0=[round(v, 3) for v in b0], b1=[round(v, 3) for v in b1]))
        print(f"{key:20s} {len(mono)/sr:5.2f}s 峰值{np.max(np.abs(mono)):.2f} "
              f"非周期度 {b0[0]:.3f}→{b1[0]:.3f}  4-8k {b0[1]:.1f}%→{b1[1]:.1f}%  "
              f"{rate or 0:.1f}字/s  {t[:20]}", flush=True)

    json.dump(rows, open(os.path.join(OUT, "lines_single.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n{len(rows)} 条单句 → {RAW} / {EQ}")


if __name__ == "__main__":
    main()
