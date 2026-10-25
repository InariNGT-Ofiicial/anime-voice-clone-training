# -*- coding: utf-8 -*-
""""跨语种还像不像久留美"——cam++ 声纹 + ASR 回检。

同一条语气（hot 档同一锚），只换目标文本语言：
  zh = 语录中文原文
  ja = 语录日语意译
比较与真人质心的余弦，以及 ASR 能否转回原意。
"""
import os, sys, glob, json, argparse
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ANIME = r"D:/WorkData/2026-10-19-03-29-21/anime-lines"
TRAINSET = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_干声_3ep/trainset"
sys.path.insert(0, ANIME)
from anime_lines import SpeakerEmbedder, find_campp_model, Transcriber, find_whisper_model  # noqa: E402


def load16k(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr).astype(np.float32)
    return x


def norm(v):
    return v / (np.linalg.norm(v) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语录复刻/_probe")
    ap.add_argument("--asr", action="store_true")
    a = ap.parse_args()

    real = []
    for line in open(os.path.join(TRAINSET, "train.list"), encoding="utf-8"):
        line = line.strip()
        if line:
            p = line.split("|", 1)[0]
            if os.path.isfile(p):
                real.append(p)

    gens = sorted(glob.glob(os.path.join(a.dir, "*.wav")))
    gens = [p for p in gens if not os.path.basename(p).startswith("_")]
    print(f"真实 {len(real)} 条 / 待评 {len(gens)} 条", flush=True)

    emb = SpeakerEmbedder(find_campp_model(), device="cuda")
    E = np.array([norm(e) for e in emb.embed_batch([load16k(p) for p in real])])
    G = np.array([norm(e) for e in emb.embed_batch([load16k(p) for p in gens])])

    # 同人上限：留一法
    lim = []
    for i in range(len(E)):
        c = norm(E[np.arange(len(E)) != i].mean(0))
        lim.append(float(E[i] @ c))
    cent = norm(E.mean(0))
    print(f"真人自身上限（留一法）: {np.mean(lim):.3f}  (±{np.std(lim):.3f})\n")

    for p, g in zip(gens, G):
        cos_c = float(g @ cent)
        per = E @ g
        cos_b = float(per.max())
        print(f"{os.path.basename(p):16s} vs 真人质心 {cos_c:.3f} | vs 最像的一条 {cos_b:.3f} | "
              f"超上限 {np.sum(per > np.mean(lim)):3d} 条")

    if a.asr:
        # 走本地缓存权重，别让 faster-whisper 联网（会卡在代理上）
        tr = Transcriber(find_whisper_model(None), device="cuda")
        print("\n--- ASR 回检（清掉标点后比对）---")
        for p in gens:
            r = tr.transcribe(p)
            # Transcriber 返回 (segs, info)；只取文本和判定的语言概率
            if isinstance(r, tuple) and len(r) == 2:
                segs, info = r
                txt = "".join(seg["text"] for seg in segs) if isinstance(segs, list) else str(segs)
                lang = info.language
                pr = info.language_probability
                top = sorted(info.all_language_probs, key=lambda x: -x[1])[:2]
                print(f"{os.path.basename(p):16s} [{lang} {pr:.2f}] {txt}")
                print(f"{'':16s} 语言前二: " + ", ".join(f"{k} {v:.2f}" for k, v in top))
            else:
                print(f"{os.path.basename(p):16s} {r}")


if __name__ == "__main__":
    main()
