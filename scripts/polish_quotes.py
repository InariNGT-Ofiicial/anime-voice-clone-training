# -*- coding: utf-8 -*-
"""语录后处理：修两件事——气口被切/不匀，以及气声过重。

诊断依据（对 zh/ja 合成 vs 真人干声实测）：
  非周期度   合成 0.68~0.69   真人 0.58~0.63   ← 气声感的根源：谐波结构散
  4-8kHz占比 合成 1.5~2.2%    真人 0.2~0.3%    ← 高频嘶声多 5~10 倍
  频谱斜率   合成 −5.5        真人 −6.3~−7.7   ← 高频衰减不足

拼接的原问题：
  1. 合成器每句尾部固定 300ms 静音、首部 58~290ms 空白；原来一刀切到「首 20ms / 尾 60ms」，
     把自然渐入和句尾衰减一起切了 ⇒ 听感上「气口和尾声被切」。
  2. 句间统一补 0.32s 静音，但句内逗号处的自然停顿有长达 1.05s 的 ⇒ 又长又匀，很不自然。

处理：
  A. 重拼：首留 60ms 自然起音、尾留 180ms 衰减；句内 >0.55s 的长停顿压到 0.38s；
     句间补到 0.36s 并加随机抖动（0.33~0.40s）。
  B. 去气声：WORLD 分析，把非周期度 ap 按倍率压低（低频 0.92×、2~5k 1.0×、>5k 留 1.15×），
     只改「噪声成分」不改 F0 与频谱包络 ⇒ 音色与音高都不动。
"""
import argparse
import glob
import os
import sys

import librosa
import numpy as np
import pyworld as pw
import soundfile as sf

SR = 32000
OUT = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语录复刻"


def load(p, sr=SR):
    x, sr0 = sf.read(p, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr0 != sr:
        x = librosa.resample(x, orig_sr=sr0, target_sr=sr)
    return x.astype(np.float64)


def voiced_ranges(x, sr, th_ratio=0.002, min_sil=0.10, abs_dbfs=-50.0):
    """按 10ms 帧找有声区间。

    阈值必须用**绝对电平（-50dBFS）**而不是相对峰值：按峰值 0.6% 判，
    「十八年后又是一条好**汉**」的「汉」是弱收、电平只有峰值的 0.4%，
    会被当成静音连整句尾部一起切掉（实测 15.18–15.46s 整段消失）。
    """
    hop = int(0.01 * sr)
    n = max(1, len(x) // hop)
    e = np.array([np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2)) for i in range(n)])
    th = max(10 ** (abs_dbfs / 20.0), np.max(e) * th_ratio)
    on = e > th
    segs, st = [], None
    for i, v in enumerate(on):
        if v and st is None:
            st = i
        elif not v and st is not None:
            if (i - st) * hop >= 0.03 * sr:
                segs.append((st * hop, i * hop))
            st = None
    if st is not None and (n - st) * hop >= 0.03 * sr:
        segs.append((st * hop, n * hop))
    # 合并间隔小于 min_sil 的段
    merged = []
    for a, b in segs:
        if merged and a - merged[-1][1] < min_sil * sr:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


def trim_one(x, sr, head=0.06, tail=0.18, inner_max=0.50, inner_target=0.32):
    """裁首尾余量 + 压缩句内超长停顿。

    注意上一版的 bug：压缩时把「原始 gap」和「补齐的静音」都拼进去了，
    结果静音反而更长（1.03s → 1.42s）。这里改成「按有声段重建」，
    每个 gap 要么原样保留（短于 inner_max），要么整段换成 inner_target 的静音。
    """
    segs = voiced_ranges(x, sr)
    if not segs:
        return x
    pieces = [("sig", segs[0])]
    prev_end = segs[0][1]
    for a, b in segs[1:]:
        gap = a - prev_end
        if gap > inner_max * sr:
            pieces.append(("sil", int(inner_target * sr)))
        else:
            pieces.append(("gap", (prev_end, a)))
        pieces.append(("sig", (a, b)))
        prev_end = b
    y = [x[max(0, segs[0][0] - int(head * sr)):segs[0][0]]]
    for kind, val in pieces:
        if kind == "sil":
            y.append(np.zeros(val, dtype=np.float64))
        else:
            y.append(x[val[0]:val[1]])
    y.append(x[segs[-1][1]:min(len(x), segs[-1][1] + int(tail * sr))])
    return np.concatenate([v for v in y if len(v)])


def stitch(paths, seed_gap=None):
    rng = np.random.default_rng(seed_gap if seed_gap is not None else 7)
    segs = []
    for p in paths:
        x = load(p)
        segs.append(trim_one(x, SR))
    out = [segs[0]]
    for s in segs[1:]:
        gap = 0.36 + rng.uniform(-0.03, 0.04)   # 0.33~0.40s，避免机械的等长
        out.append(np.zeros(int(gap * SR), dtype=np.float64))
        out.append(s)
    return np.concatenate(out)


def hf_shelf(x, sr, f_at=4000.0, gdb=-6.0, gdb_mid=-2.0):
    """高频搁架：1kHz 以下不动，1–4k 渐降到 gdb_mid，4–8k 降到 gdb，8k 以上保持。

    这条路线**不重合成**，所以字一个都不会丢——这是它赢过 WORLD ap 压缩的原因：
    WORLD 会把「十八年后又是一条好**汉**」的「汉」压成「河」、「天不怕」压成「天不安」
    （实测 k=0.78 和 k=0.90 都一样错，是重合成本身的问题，不是压缩强度的问题）。
    """
    X = np.fft.rfft(x)
    fr = np.fft.rfftfreq(len(x), 1.0 / sr)
    g = np.ones_like(fr)
    m1 = (fr > 1000) & (fr <= f_at)
    g[m1] = np.linspace(1.0, 10 ** (gdb_mid / 20), m1.sum())
    m2 = (fr > f_at) & (fr <= 8000)
    g[m2] = np.linspace(10 ** (gdb_mid / 20), 10 ** (gdb / 20), m2.sum())
    g[fr > 8000] = 10 ** (gdb / 20)
    return np.fft.irfft(X * g, n=len(x))


def debreath(y, k=0.78, weak_floor=0.30):
    """压低非周期度（去气声），但**按帧能量加权**——弱音/句尾少压。

    上一版一律乘同一个系数，结果句尾弱字依赖的气声也被削掉：
    「十八年后又是一条好汉」丢了「好汉」、「間違いない」变「間違いね」。
    现在强帧按 k 压，弱帧趋近不压：句尾的字能保住，持续长音的气声才被压下去。
    """
    x = y.astype(np.float64)
    f0, t = pw.dio(x, SR, frame_period=5.0)
    f0 = pw.stonemask(x, f0, t, SR)
    sp = pw.cheaptrick(x, f0, t, SR)
    ap = pw.d4c(x, f0, t, SR)

    # 每帧能量（与 WORLD 帧对齐：5ms 帧移）
    hop = int(SR * 0.005)
    n = len(f0)
    rms = np.zeros(n)
    for i in range(n):
        seg = x[min(i * hop, len(x) - 1): min(i * hop + 320, len(x))]
        rms[i] = np.sqrt(np.mean(seg ** 2)) if seg.size else 0.0
    ref = np.percentile(rms[rms > 0], 85) if np.any(rms > 0) else 1.0
    g = np.clip(rms / (ref + 1e-9), weak_floor, 1.0)
    coeff = 1.0 - g * (1.0 - k)      # 强帧→k，弱帧→1
    # 只压浊音帧。清辅音（p/t/k/s）本身靠噪声成分，压了会糊：
    # 实测「天不怕」被压成「天不安」——p 的爆破音被削掉。
    coeff = np.where(f0 > 0, coeff, 1.0)

    freqs = np.linspace(0, SR / 2, sp.shape[1])
    w = np.ones_like(freqs)
    w[freqs < 2000] = 0.94
    w[(freqs >= 2000) & (freqs < 5000)] = 1.0
    w[freqs >= 5000] = 1.12
    ap2 = ap * coeff[:, None] * w[None, :]
    z = pw.synthesize(f0, sp, ap2, SR, frame_period=5.0)
    return z


def finish(z, sr, ceil=0.89):
    z = np.asarray(z, dtype=np.float64)
    peak = float(np.max(np.abs(z))) + 1e-9
    z = z / peak * ceil
    n = int(0.005 * sr)
    z[:n] *= np.linspace(0, 1, n)
    z[-n:] *= np.linspace(1, 0, n)
    return z.astype(np.float32)


def breath_metrics(y):
    x = np.asarray(y, dtype=np.float64)
    f0, t = pw.dio(x, SR, frame_period=5.0)
    f0 = pw.stonemask(x, f0, t, SR)
    sp = pw.cheaptrick(x, f0, t, SR)
    ap = pw.d4c(x, f0, t, SR)
    v = f0 > 0
    if v.sum() < 10:
        return (0, 0, 0)
    freqs = np.linspace(0, SR / 2, sp.shape[1])
    P = sp[v].mean(0)
    hi = (freqs > 4000) & (freqs < 8000)
    m = (freqs > 300) & (freqs < 6000)
    sl = np.polyfit(np.log2(np.maximum(freqs[m], 1)), 10 * np.log10(np.maximum(P[m], 1e-12)), 1)[0]
    return float(ap[v].mean()), float(P[hi].sum() / P.sum() * 100), sl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, default=0.78, help="强帧 ap 倍率（弱帧按能量加权趋近 1）")
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--mode", choices=["eq", "world", "restich"], default="eq",
                    help="eq=高频搁架(默认,不丢字)｜world=ap压缩(降非周期度但会咬字)｜restich=只重拼")
    ap.add_argument("--gdb", type=float, default=-6.0, help="eq 模式 4k 以上衰减 dB")
    a = ap.parse_args()

    for qid, n in (("dingxie", 5), ("lidaxiao", 4)):
        for lk in ("zh", "ja"):
            parts = [os.path.join(OUT, "_parts", f"{lk}_{qid}_{i+1:02d}.wav") for i in range(n)]
            parts = [p for p in parts if os.path.exists(p)]
            if not parts:
                continue
            y = stitch(parts)
            before = breath_metrics(y)
            if a.mode == "world":
                z = finish(debreath(y, a.k), SR)
            elif a.mode == "restich":
                z = finish(y, SR)
            else:
                z = finish(hf_shelf(y, SR, 4000.0, a.gdb, a.gdb * 0.33), SR)
            after = breath_metrics(z)
            dst = os.path.join(a.out_dir, f"{qid}_{lk}_polish.wav")
            sf.write(dst, z, SR)
            print(f"{qid}_{lk}: 非周期度 {before[0]:.3f}→{after[0]:.3f} | "
                  f"4-8k {before[1]:.1f}%→{after[1]:.1f}% | 斜率 {before[2]:.2f}→{after[2]:.2f} | "
                  f"{len(z)/SR:.2f}s → {os.path.basename(dst)}", flush=True)


if __name__ == "__main__":
    main()
