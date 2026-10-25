# -*- coding: utf-8 -*-
"""破音 / 尖叫做得上去没有 —— 客观诊断器。

只回答两件事，别的一概不测：
  1) 有没有「劈」：帧级周期度（归一化自相关峰）。
     1.0 = 纯周期音；<0.45 = 噪声/破音；0.45~0.65 = 沙。
  2) 高音区有没有上去：前 30% 的 F0 中位 vs 全句中位（半音差），
     以及「八度乱跳率」= 偏离句内中位 >±6 半音的帧占比。

用法：
  python diag_roughness.py out.wav [more.wav ...]        # 汇总表
  python diag_roughness.py out.wav --timeline            # 逐 100ms 定位劈在哪
参考值（久留美 157 条微调模型，32kHz 输出版本）：
  干净尖叫：前30% 600Hz±、起句落差 +0.3~+1.0st、乱跳 13~19%、周期度 0.85~0.90
  劈掉的  ：前30% 374Hz、起落 -6.4st、乱跳 50%、周期度 0.76
"""
import argparse
import os
import sys

import numpy as np
import librosa
import soundfile as sf

SR_INTERNAL = 32000
HOP = 320  # 10 ms


def periodicity(y, sr, win=1024, hop=HOP):
    n = 1 + (len(y) - win) // hop
    out = np.zeros(max(n, 0), dtype=np.float32)
    for i in range(n):
        seg = y[i * hop:i * hop + win]
        seg = seg - seg.mean()
        if np.dot(seg, seg) < 1e-8:
            continue
        ac = np.correlate(seg, seg, mode="full")[win - 1:]
        lo, hi = int(sr / 1200), min(int(sr / 70), len(ac) - 1)
        if hi > lo:
            out[i] = float(np.max(ac[lo:hi]) / ac[0])
    return out


def load(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR_INTERNAL:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR_INTERNAL)
        sr = SR_INTERNAL
    return y, sr


def measure(path):
    y, sr = load(path)
    f0 = librosa.yin(y, fmin=90, fmax=1200, sr=sr, frame_length=2048, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0]
    per = periodicity(y, sr)
    n = min(len(f0), len(rms), len(per))
    f0, rms, per = f0[:n], rms[:n], per[:n]
    ok = np.isfinite(f0) & (rms > np.percentile(rms, 30))
    if not ok.any():
        return None
    med = float(np.median(f0[ok]))
    k = int(n * 0.3)
    okh = ok[:k]
    head = float(np.median(f0[:k][okh])) if okh.any() else 0.0
    bad = per < 0.45
    longest = cur = 0
    for b in bad:
        cur = cur + 1 if b else 0
        longest = max(longest, cur)
    return dict(
        dur=round(len(y) / sr, 2),
        head=round(head),
        med=round(med),
        drop_st=round(12 * np.log2(head / med), 1) if head > 0 else 0.0,
        octave_jump_pct=round(float(np.mean(np.abs(12 * np.log2(f0[ok] / med)) > 6) * 100)),
        periodicity=round(float(np.median(per[ok])), 2),
        rough_pct=round(float(np.mean(per[ok] < 0.5) * 100)),
        longest_rough_s=round(longest * HOP / sr, 2),
        peak_db=round(20 * np.log10(max(float(np.max(np.abs(y))), 1e-9)), 1),
        clip_pct=round(float(np.mean(np.abs(y) > 0.999)) * 100, 3),
    )


def timeline(path):
    y, sr = load(path)
    f0 = librosa.yin(y, fmin=90, fmax=1200, sr=sr, frame_length=2048, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0]
    per = periodicity(y, sr)
    n = min(len(f0), len(per))
    print(f"\n=== {os.path.basename(path)} 逐 100ms ===")
    print("   t(s)    F0   per   RMS(dB)  状态")
    for i in range(0, n, 10):
        seg = slice(i, i + 10)
        rdb = 20 * np.log10(max(float(np.mean(rms[seg])), 1e-9))
        pm = float(np.median(per[seg]))
        fm = float(np.median(f0[seg]))
        if rdb < -45:
            flag = "·"
        elif pm < 0.45:
            flag = "破音/噪声"
        elif pm < 0.65:
            flag = "沙"
        else:
            flag = ""
        print(f"  {i*HOP/sr:5.2f} {fm:6.0f} {pm:5.2f} {rdb:7.1f}  {flag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--timeline", action="store_true")
    a = ap.parse_args()
    for p in a.wavs:
        if not os.path.exists(p):
            print("MISS", p)
            continue
        if a.timeline:
            timeline(p)
            continue
        m = measure(p)
        if not m:
            print(f"{os.path.basename(p):40s} 无有效语音")
            continue
        verdict = "OK" if (m["drop_st"] > -3 and m["octave_jump_pct"] < 25) else "劈"
        print(f"{os.path.basename(p):40s} {verdict:3s} "
              f"前30%={m['head']:4d}Hz 全句={m['med']:4d}Hz 起落={m['drop_st']:+5.1f}st "
              f"乱跳={m['octave_jump_pct']:3d}% 周期度={m['periodicity']:.2f} "
              f"最长劈={m['longest_rough_s']:.2f}s 削波={m['clip_pct']:.2f}% {m['dur']:.2f}s")


if __name__ == "__main__":
    main()
