# -*- coding: utf-8 -*-
"""单句原样呈现（v3）：模型输出是什么就给什么，不裁剪、不拼接、不归一化。

  lines_raw_v3/<key>.wav   _parts_v3 的逐采样复制，一个字节的值都不改
  lines_eq_v3/<key>.wav    同一段，仅 4kHz 以上 −6dB 搁架（时间轴不动）

v1 的 lines_raw/lines_eq 在那次重跑前已删，对照音频补回了 _v2_lines_raw/
（先从 _parts/ 原样复制，再做同一套搁架 —— 与 v3（即新版）完全同一条处理链，
 所以两组差异只来自权重）。
"""
import glob
import json
import os
import shutil

import numpy as np
import pyworld as pw
import soundfile as sf

OUT = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语录复刻"
PARTS_V2 = os.path.join(OUT, "_parts")
PARTS_V3 = os.path.join(OUT, "_parts_v3")
RAW = os.path.join(OUT, "lines_raw_v3")
EQ = os.path.join(OUT, "lines_eq_v3")
RAW2 = os.path.join(OUT, "_v2_lines_raw")
EQ2 = os.path.join(OUT, "_v2_lines_eq")


def hf_shelf(x, sr, f_at=4000.0, gdb=-6.0, gdb_mid=-2.0):
    X = np.fft.rfft(x)
    fr = np.fft.rfftfreq(len(x), 1.0 / sr)
    g = np.ones_like(fr)
    m1 = (fr > 1000) & (fr <= f_at)
    g[m1] = np.linspace(1.0, 10 ** (gdb_mid / 20), m1.sum())
    m2 = (fr > f_at) & (fr <= 8000)
    g[m2] = np.linspace(10 ** (gdb_mid / 20), 10 ** (gdb / 20), m2.sum())
    g[fr > 8000] = 10 ** (gdb / 20)
    return np.fft.irfft(X * g, n=len(x))


def breath(y, sr):
    x = np.asarray(y, dtype=np.float64)
    f0, t = pw.dio(x, sr, frame_period=5.0)
    f0 = pw.stonemask(x, f0, t, sr)
    sp = pw.cheaptrick(x, f0, t, sr)
    ap = pw.d4c(x, f0, t, sr)
    v = f0 > 0
    if v.sum() < 10:
        return 0.0, 0.0, 0.0
    freqs = np.linspace(0, sr / 2, sp.shape[1])
    P = sp[v].mean(0)
    hi = (freqs > 4000) & (freqs < 8000)
    m = (freqs > 300) & (freqs < 6000)
    sl = np.polyfit(np.log2(np.maximum(freqs[m], 1)),
                    10 * np.log10(np.maximum(P[m], 1e-12)), 1)[0]
    return float(ap[v].mean()), float(P[hi].sum() / P.sum() * 100), float(sl)


def core_dur(x, sr, th_ratio=0.008):
    e = np.abs(x)
    if e.size == 0:
        return 0.0
    idx = np.where(e > max(e.max() * th_ratio, 1e-4))[0]
    return (idx[-1] - idx[0]) / sr if idx.size > 2 else 0.0


def tail_metrics(x, sr):
    """句尾自然收尾指标：最后 10% 相对句内 90 分位的电平、5ms 包络末段衰减时长"""
    n = int(0.005 * sr)
    k = len(x) // n
    r = np.sqrt((x[:k * n].reshape(k, n) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(r + 1e-12)
    ref = np.percentile(db, 90)
    m = max(1, int(len(x) * 0.10))
    tail_db = 20 * np.log10(np.sqrt((x[-m:] ** 2).mean()) + 1e-12) - ref
    thr = ref - 40.0
    idx = len(db) - 1
    while idx > 0 and db[idx] < thr:
        idx -= 1
    fall = (len(db) - 1 - idx) * 0.005
    return float(tail_db), float(fall)


def process(parts_dir, raw_dir, eq_dir, exp, cps_map, txt):
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(eq_dir, exist_ok=True)
    rows = []
    for p in sorted(glob.glob(os.path.join(parts_dir, "*.wav"))):
        name = os.path.basename(p)
        lang, qid, idx = name[:-4].split("_")
        key = f"{qid}_{lang}_{idx}"
        shutil.copy2(p, os.path.join(raw_dir, key + ".wav"))

        x, sr = sf.read(p, dtype="float32", always_2d=True)
        mono = x.mean(1)
        z = hf_shelf(mono.astype(np.float64), sr)
        sf.write(os.path.join(eq_dir, key + ".wav"), z.astype(np.float32), sr)

        b0, b1 = breath(mono, sr), breath(z, sr)
        td, fall = tail_metrics(mono, sr)
        t = txt.get((qid, lang, int(idx)), "")
        info = cps_map.get(f"{lang}|{qid}|{int(idx)}", {})
        cd = core_dur(mono, sr)
        rows.append(dict(key=key, qid=qid, lang=lang, idx=int(idx), exp=exp,
                         dur=round(len(mono) / sr, 3), core=round(cd, 3),
                         peak=round(float(np.max(np.abs(mono))), 3),
                         rms=round(float(np.sqrt((mono ** 2).mean())), 4),
                         seed=info.get("seed"),
                         cps=round(len(t) / max(cd, 1e-6), 2) if t else None,
                         tail_db=round(td, 1), tail_fall=round(fall, 3),
                         text=t, b0=[round(v, 3) for v in b0], b1=[round(v, 3) for v in b1]))
        print(f"{exp} {key:20s} {len(mono)/sr:5.2f}s 尾10% {td:6.1f}dB 衰减{fall*1000:4.0f}ms "
              f"非周期 {b0[0]:.3f}→{b1[0]:.3f} 4-8k {b0[1]:.1f}%→{b1[1]:.1f}%  {t[:18]}",
              flush=True)
    return rows


def main():
    txt = {}
    for m in json.load(open(os.path.join(OUT, "quotes.json"), encoding="utf-8")):
        for i, ln in enumerate(m["lines_zh"], 1):
            txt[(m["id"], "zh", i)] = ln
        for i, ln in enumerate(m["lines_ja"], 1):
            txt[(m["id"], "ja", i)] = ln

    c3 = json.load(open(os.path.join(OUT, "_cps_kurumi_v3.json"), encoding="utf-8"))
    rows3 = process(PARTS_V3, RAW, EQ, "kurumi_v3", c3, txt)

    print()
    # v2：用同一 _parts（v1 原样输出）重做一份对照，口径与 v3 完全一致
    rows2 = process(PARTS_V2, RAW2, EQ2, "kurumi_v2", {}, txt)

    json.dump(rows3, open(os.path.join(OUT, "lines_single_v3.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(rows2, open(os.path.join(OUT, "_v2_lines_single.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\nv3 {len(rows3)} 条 / v2 {len(rows2)} 条")

    # 直接对比表
    d2 = {r["key"]: r for r in rows2}
    print("\n=== v2 vs v3 同句对照（尾 10% 相对句内 90 分位，越负收得越干净）===")
    for r in rows3:
        o = d2.get(r["key"])
        if not o:
            continue
        print(f"{r['key']:20s} v2 {o['tail_db']:6.1f}dB/{o['tail_fall']*1000:4.0f}ms → "
              f"v3 {r['tail_db']:6.1f}dB/{r['tail_fall']*1000:4.0f}ms   "
              f"时长 {o['dur']:.2f}→{r['dur']:.2f}s")


if __name__ == "__main__":
    main()
