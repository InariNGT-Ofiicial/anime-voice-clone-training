# -*- coding: utf-8 -*-
"""变调质量评估：F0 / 周期度 / **共振峰有没有被抬** / 瞬态有没有被磨。

关键指标：
  ltas_peak / ltas_centroid —— 长时平均谱的峰位与重心。人声的腔体（共振峰）在 500~3kHz，
      变调若把共振峰一起抬，这两个数会按 2^(n/12) 成比例上移；保持共振峰则基本不动。
  flux_max —— 谱通量的峰值（辅音/起音的锐度）。相位声码器式变调会把它磨钝。
  ap_mean —— WORLD 估的非周期度均值（气声/噪声成分），越高越"沙"。
"""
import os
import sys

import numpy as np
import librosa
import soundfile as sf

SR = 32000
HOP = 320


def load(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y, SR


def ltas(y, sr):
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP)) ** 2
    L = S.mean(axis=1)
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    m = (f > 150) & (f < 6000)
    Lm, fm = L[m], f[m]
    # 平滑后找峰，避免单根谐波当峰
    Ls = librosa.amplitude_to_db(Lm + 1e-12)
    from scipy.ndimage import uniform_filter1d
    Ls = uniform_filter1d(Ls, size=max(3, len(Ls) // 120))
    peak = float(fm[int(np.argmax(Ls))])
    cen = float(np.sum(fm * Lm) / np.sum(Lm))
    return peak, cen


def env_peak(y, sr):
    """频谱包络（倒谱低通）的峰位 —— 与 F0 无关，才是「腔体/共振峰」的度量。
    倒谱截断到 3ms（≈330Hz 分辨率）⇒ 只留包络，抹掉谐波梳。

    注意：不要用 LTAS 峰判断共振峰 —— F0 一旦超过 F1，谱峰会被谐波带走（实测 world+12 会被误判成 1203Hz）。
    """
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
    logmag = np.log(S + 1e-8)
    cep = np.fft.irfft(logmag, axis=0)
    q = int(sr * 0.003)  # 3ms 以下保留
    cep[q:len(cep) - q] = 0.0
    env = np.fft.rfft(cep, axis=0)[:S.shape[0]].real
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    m = (f > 200) & (f < 5000)
    E = np.exp(env[m]).mean(axis=1)
    Em, fm = E, f[m]
    from scipy.ndimage import uniform_filter1d
    Es = uniform_filter1d(Em, size=max(3, len(Em) // 150))
    return float(fm[int(np.argmax(Es))])


def flux_max(y, sr):
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP))
    d = np.diff(S, axis=1)
    d = np.maximum(d, 0).sum(axis=0)
    return float(np.percentile(d, 99.5))


def ap_mean(path):
    try:
        import pyworld as pw
        y, sr = load(path)
        f0, t = pw.dio(y.astype(np.float64), sr, frame_period=5.0)
        f0 = pw.stonemask(y.astype(np.float64), f0, t, sr)
        apw = pw.d4c(y.astype(np.float64), f0, t, sr)
        v = f0 > 0
        return float(np.mean(apw[v])) if v.any() else 0.0
    except Exception:
        return 0.0


def evaluate(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from audio_metrics import measure
    m = measure(path)
    y, sr = load(path)
    peak, cen = ltas(y, sr)
    ep = env_peak(y, sr)
    return dict(name=os.path.basename(path), dur=m["dur"], head=m["head"], med=m["med"],
                drop=m["drop"], jump=m["jump"], per=m["per"],
                ltas_peak=round(peak), ltas_cen=round(cen), env_peak=round(ep),
                flux=round(flux_max(y, sr), 2), ap=round(ap_mean(path), 3))


if __name__ == "__main__":
    print(f"{'file':34s}{'前30%':>7}{'全句':>7}{'起落':>7}{'乱跳':>6}{'周期度':>7}{'包络峰':>8}{'瞬态':>7}{'ap':>6}")
    for p in sys.argv[1:]:
        if not os.path.exists(p):
            print("MISS", p)
            continue
        r = evaluate(p)
        print(f"{r['name']:34s}{r['head']:7d}{r['med']:7d}{r['drop']:+7.1f}{r['jump']:5d}%{r['per']:7.2f}"
              f"{r['env_peak']:8d}{r['flux']:7.2f}{r['ap']:6.3f}")
