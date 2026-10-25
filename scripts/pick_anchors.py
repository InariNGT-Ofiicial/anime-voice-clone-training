# -*- coding: utf-8 -*-
"""现场扫描训练集，按实测特征挑「语气锚」，不依赖任何中间表（中间表会串）。

输出 tone_anchors.json，含每条实测值，供 tone_eval3.py 直接读取。
"""
import argparse
import glob
import json
import os
import warnings

import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore")

TRAINSET = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_干声_3ep/trainset"
TEXTS = {}


def feat(path):
    import librosa
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    dur = len(x) / sr
    if sr != 16000:
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    f0 = librosa.yin(x, fmin=90, fmax=800, sr=16000, frame_length=1024, hop_length=160)
    rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=160)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    ok = np.isfinite(f0) & (f0 > 90) & (f0 < 800) & (rms > np.percentile(rms, 25))
    f = f0[ok]
    if len(f) < 20:
        return None
    p10, p90 = np.percentile(f, 10), np.percentile(f, 90)
    rn = rms / (rms.max() + 1e-9)
    return dict(dur=dur, f0_med=float(np.median(f)), f0_p90=float(p90),
                span_st=float(12 * np.log2(p90 / max(p10, 1e-6))),
                e_var=float(np.std(rn) / (np.mean(rn) + 1e-9)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:/WorkData/2026-10-19-03-29-21/gpt-sovits-train/tone_anchors.json")
    a = ap.parse_args()

    # 文本从 train.list 取（路径与 wav 一一对应）
    texts = {}
    for line in open(os.path.join(TRAINSET, "train.list"), encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        p, spk, lang, t = line.split("|", 3)
        texts[os.path.normcase(os.path.abspath(p))] = t

    cands = []
    for p in glob.glob(os.path.join(TRAINSET, "ep*", "*.wav")):
        if not 3.0 <= (lambda: sf.info(p).duration)() <= 6.5:
            continue
        f = feat(p)
        if not f:
            continue
        t = texts.get(os.path.normcase(os.path.abspath(p)), "")
        if not t:
            continue
        f.update(path=os.path.abspath(p), text=t,
                 cps=len(t) / f["dur"], ep=os.path.basename(os.path.dirname(p)))
        cands.append(f)

    print(f"候选 {len(cands)} 条（3.0~6.5s，有文本）")

    def pick(tag, key, reverse, cond=None):
        pool = [c for c in cands if (cond is None or cond(c))]
        pool.sort(key=key, reverse=reverse)
        return pool[0] if pool else None

    anchors = {}
    # 平静：跨度最小 + 能量平稳，且 F0 不偏离整体中位太多
    f0s = np.array([c["f0_med"] for c in cands])
    med = float(np.median(f0s))
    anchors["calm"] = pick("calm", key=lambda c: c["span_st"] + c["e_var"] * 5, reverse=False,
                           cond=lambda c: abs(c["f0_med"] - med) < 80)
    # 激动：跨度最大 + 能量起伏大，F0 不极端
    anchors["hot"] = pick("hot", key=lambda c: c["span_st"] * c["e_var"], reverse=True,
                          cond=lambda c: c["f0_med"] < 420)
    # 尖叫：F0 中位最高
    anchors["shout"] = pick("shout", key=lambda c: c["f0_med"], reverse=True)

    out = {}
    for k, v in anchors.items():
        if not v:
            raise SystemExit(f"没挑到 {k}")
        out[k] = {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                  for kk, vv in v.items()}
        print(f"\n[{k}] {v['ep']}/{os.path.basename(v['path'])}")
        print(f"     {v['dur']:.2f}s  f0={v['f0_med']:.0f}Hz(p90 {v['f0_p90']:.0f})  "
              f"span={v['span_st']:.1f}st  e_var={v['e_var']:.2f}  cps={v['cps']:.2f}")
        print(f"     {v['text']}")

    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n→ {a.out}")
    print("\n三条之间应明显不同：calm 的 span 小、hot 的 span 大、shout 的 f0_med 高且 p90 很高。")
    for k, v in out.items():
        print(f"  {k:6s} f0={v['f0_med']:5.0f} span={v['span_st']:5.1f} e_var={v['e_var']:.2f} dur={v['dur']:.2f}s")


if __name__ == "__main__":
    main()
