# -*- coding: utf-8 -*-
"""修音（WORLD 声码器）：只改 F0 曲线，共振峰（腔体）原样不动。

为什么不用「整条重采样 / 相位声码器」：
  那种做法把共振峰一起抬上去，人声腔体被改小 ⇒ 像另一个人 + 金属拖尾 ⇒ 机械感。
  WORLD 把声音拆成「F0 曲线 + 频谱包络 + 非周期成分」三件：
  改 F0 时包络原封不动 ⇒ 同一个人、只是唱高了。

能做三件修音动作：
  --shift 12            整条升 12 半音（包络不变）
  --lift 0.45:7         只把前 45% 抬 7 半音，再平滑落回 0（治「前半区上不去」）
  --fix                 修破音：填掉断续、拉回八度乱跳、降低坏帧的噪声成分
  --formant -1          想让腔体也小一点时，包络按半音数一起弯（默认 0 = 不动）
"""
import argparse
import os

import numpy as np
import soundfile as sf
import pyworld as pw

SR = 32000
FP = 5.0  # 5ms 帧移


def load(path, sr=SR):
    y, sr0 = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr0 != sr:
        import librosa
        y = librosa.resample(y, orig_sr=sr0, target_sr=sr)
    return y.astype(np.float64), sr


def analyze(y, sr):
    f0, t = pw.dio(y, sr, frame_period=FP)
    f0 = pw.stonemask(y, f0, t, sr)
    sp = pw.cheaptrick(y, f0, t, sr)
    ap = pw.d4c(y, f0, t, sr)
    return f0, t, sp, ap


def smooth_curve(f0, k=7, jump_th=5.0):
    """中值 + 均值平滑；偏离局部中位超 jump_th 半音的（八度乱跳）拉回"""
    f = f0.copy()
    v = f > 0
    if v.sum() < 10:
        return f
    med = f.copy()
    half = k // 2
    for i in np.where(v)[0]:
        seg = f[max(0, i - half):i + half + 1]
        seg = seg[seg > 0]
        if seg.size:
            med[i] = np.median(seg)
    bad = v & (np.abs(12 * np.log2(np.maximum(f, 1) / np.maximum(med, 1))) > jump_th)
    f[bad] = med[bad]
    for i in np.where(v)[0]:
        seg = f[max(0, i - 1):i + 2]
        seg = seg[seg > 0]
        if seg.size:
            f[i] = seg.mean()
    return f


def fill_breaks(f0, rms, th=0.02):
    """把「有声但 F0 掉了」的短空档按两侧线性插值补上（治破音的断续感）"""
    f = f0.copy()
    v = f > 0
    loud = rms > th * np.max(rms) if np.max(rms) > 0 else np.zeros(len(rms), bool)
    idx = np.where(v)[0]
    if idx.size < 4:
        return f
    for i in range(1, len(f) - 1):
        if f[i] == 0 and loud[min(i, len(loud) - 1)]:
            left = idx[idx < i]
            right = idx[idx > i]
            if left.size and right.size and (right[0] - left[-1]) <= 20:
                a, b = f[left[-1]], f[right[0]]
                w = (i - left[-1]) / (right[0] - left[-1])
                f[i] = a * (1 - w) + b * w
    return f


def semitone_curve(n, shift=0.0, lift="", fix_jump=0.0):
    c = np.full(n, float(shift), dtype=np.float64)
    if lift:
        frac, st = lift.split(":")
        frac, st = float(frac), float(st)
        bound = int(n * frac)
        ramp = max(1, int(n * 0.12))
        c[:bound] = st
        for i in range(bound, min(n, bound + ramp)):
            c[i] = st * (1 - (i - bound) / ramp)
    return c


def warp_envelope(sp, sr, semitones):
    """--formant：把频谱包络按半音数一起弯（默认不用）"""
    if abs(semitones) < 1e-6:
        return sp
    n_bin = sp.shape[1]
    freqs = np.linspace(0, sr / 2, n_bin)
    ratio = 2.0 ** (semitones / 12.0)
    src = freqs / ratio
    out = np.empty_like(sp)
    for i in range(sp.shape[0]):
        out[i] = np.interp(src, freqs, sp[i], left=sp[i][0], right=sp[i][-1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--lift", default="")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--formant", type=float, default=0.0)
    ap.add_argument("--derease", type=float, default=0.6, help="--fix 时坏帧的非周期度乘数")
    a = ap.parse_args()

    y, sr = load(a.src)
    f0, t, sp, apw = analyze(y, sr)
    rms = np.array([np.sqrt(np.mean(y[int(i * sr * FP / 1000):int(i * sr * FP / 1000) + 320] ** 2))
                    for i in range(len(f0))])

    if a.fix:
        f0 = fill_breaks(f0, rms)
        # 坏帧（能量高但 F0 缺失/乱跳）降低噪声成分
        from audio_metrics import periodicity
        per = periodicity(y.astype(np.float32), sr, win=1024, hop=int(sr * FP / 1000))
        per = np.pad(per, (0, max(0, len(f0) - len(per))), constant_values=1.0)[:len(f0)]
        rough = (per < 0.45) & (rms > 0.1 * np.max(rms))
        apw[rough] = (apw[rough] * a.derease).clip(0.02, 1.0)
        f0 = smooth_curve(f0)

    c = semitone_curve(len(f0), a.shift, a.lift)
    new_f0 = f0 * (2.0 ** (c / 12.0))
    new_f0[f0 <= 0] = 0.0
    sp2 = warp_envelope(sp, sr, a.formant)
    z = pw.synthesize(new_f0, sp2, apw, sr, frame_period=FP)
    z = z / (np.max(np.abs(z)) + 1e-9) * 0.7
    sf.write(a.out, z.astype(np.float32), sr)

    from audio_metrics import measure
    m = measure(a.out)
    print(f"{os.path.basename(a.out):32s} 前30%={m['head']}Hz 全句={m['med']}Hz 起落={m['drop']:+.1f}st "
          f"乱跳={m['jump']}% 周期度={m['per']:.2f} 包络峰={m['env_peak']}Hz {m['dur']}s")


if __name__ == "__main__":
    main()
