# -*- coding: utf-8 -*-
"""shout（崩溃尖叫）档定版生成器 —— 两条路线，读 shout_preset.json 直接出活。

用户 2026-10-20 听完 12 个候选后选定：
  主路线 = F（双锚融合 + 短喊句 + seed 31）
  备用路线 = WORLD hot +9 半音（对已有 hot 档整体修音，腔体不动）

用法：
  python gen_shout.py -o out.wav                        # 主路线（默认）
  python gen_shout.py -o out.wav --text "…"             # 改文本，其余照定版
  python gen_shout.py -o out.wav --seed 7               # 想更冲一点，用 B 的种子
  python gen_shout.py -o out.wav --mode world           # 备用路线：修音
  python gen_shout.py -o out.wav --mode world --shift 12

为什么默认 seed 31 而不是 7（B）：两者乱跳都在 20% 以内，但 F 的起句更靠上
（617 vs 601Hz）、全句更稳（605 vs 567Hz）、起落几乎持平（+0.3 vs +1.0st），
听感上「一开口就在高音区」，没有 B 那种「先顶一下再上去」。
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = r"D:/AI-Voice/02_GPT-SoVITS"
PRESET = os.path.join(HERE, "shout_preset.json")

# 锚少 3 秒会被 GPT-SoVITS 的 3~10s 文本校验拒掉：0049 只有 2.22s，尾部补静音
MIN_REF_SEC = 3.30


def load_texts(trainset):
    texts = {}
    lp = os.path.join(trainset, "train.list")
    for line in open(lp, encoding="utf-8"):
        line = line.strip()
        if line:
            p, spk, lang, t = line.split("|", 3)
            texts[os.path.normcase(os.path.abspath(p))] = t
    return texts


def pad_to(path, out_dir, min_sec=MIN_REF_SEC):
    """锚太短就尾补静音（不改内容，只过时长校验）"""
    import librosa
    info = sf.info(path)
    if info.duration >= min_sec:
        return path
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    need = int(np.ceil((min_sec - info.duration) * sr))
    y = np.concatenate([y, np.zeros((need, y.shape[1]), dtype="float32")])
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, f"anchor_{os.path.basename(path)[:-4]}_pad.wav")
    sf.write(dst, y, sr)
    print(f"  锚补长 {os.path.basename(path)}: {info.duration:.2f}s → {min_sec:.2f}s")
    return dst


def pick_weights():
    sov = sorted(glob.glob(os.path.join(ROOT, "SoVITS_weights_v2", "kurumi_v2*.pth")),
                 key=lambda p: int(re.findall(r"_e(\d+)", p)[-1]))[-1]
    gpt = sorted(glob.glob(os.path.join(ROOT, "GPT_weights_v2", "kurumi_v2*.ckpt")),
                 key=lambda p: int(re.findall(r"-e(\d+)", p)[-1]))[-1]
    return sov, gpt


class FakeFile:
    """inp_refs 只认 Gradio File（取 .name），传字符串会被静默忽略（坑 #15）"""
    def __init__(self, path):
        self.name = path


def synth(ref, ref_text, text, refs=None, seed=7, top_p=1, temperature=1):
    import torch
    from GPT_SoVITS.inference_webui import get_tts_wav
    from tools.i18n.i18n import I18nAuto
    i18n = I18nAuto()
    torch.manual_seed(seed)
    out = list(get_tts_wav(ref_wav_path=ref, prompt_text=ref_text,
                           prompt_language=i18n("日文"), text=text,
                           text_language=i18n("日文"),
                           top_p=top_p, temperature=temperature, inp_refs=refs))
    sr, audio = out[-1]
    return audio, sr


def promote(y, sr, ceiling=0.89):
    """5ms 起落消爆音 + 峰值归一到 -1dBFS 左右。

    get_tts_wav 直接返回 int16，先归一成 float32 再动包络，否则 ufunc 会报 cast 错。
    """
    y = np.asarray(y)
    if np.issubdtype(y.dtype, np.integer):
        y = y.astype(np.float32) / 32768.0
    else:
        y = y.astype(np.float32)
    n = int(0.005 * sr)
    if len(y) > 2 * n:
        y = y.copy()
        y[:n] *= np.linspace(0, 1, n)
        y[-n:] *= np.linspace(1, 0, n)
    peak = float(np.max(np.abs(y))) + 1e-9
    return (y / peak * ceiling).astype(np.float32)


def world_shift(src, dst, shift):
    """调 repitch_world 的内部函数：只改 F0，包络原样"""
    import pyworld as pw
    import repitch_world as rw
    y, sr = rw.load(src)
    f0, t, sp, apw = rw.analyze(y, sr)
    new_f0 = f0 * (2.0 ** (shift / 12.0))
    new_f0[f0 <= 0] = 0.0
    z = pw.synthesize(new_f0, sp, apw, sr, frame_period=rw.FP)
    z = z / (np.max(np.abs(z)) + 1e-9) * 0.7
    sf.write(dst, z.astype(np.float32), sr)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--preset", default=PRESET)
    ap.add_argument("--mode", choices=["gen", "world"], default="gen")
    ap.add_argument("--text", default="")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--shift", type=float, default=None, help="仅 --mode world 有效")
    a = ap.parse_args()

    P = json.load(open(a.preset, encoding="utf-8"))
    gen = P["primary"]
    alt = P["fallback"]
    seed = a.seed if a.seed is not None else gen["seed"]
    text = a.text or gen["text"]

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    os.chdir(ROOT)
    sov, gpt = pick_weights()
    from GPT_SoVITS.inference_webui import change_gpt_weights, change_sovits_weights
    change_gpt_weights(gpt_path=gpt)
    change_sovits_weights(sovits_path=sov)
    print(f"权重 {os.path.basename(sov)} / {os.path.basename(gpt)}")

    tmp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "_tmp_shout")
    texts = load_texts(P["trainset"])

    if a.mode == "gen":
        refs_paths = [pad_to(p, tmp) for p in gen["anchors"]]
        # prompt_text 用主锚（anchors[0]）自己的原文
        pt = texts[os.path.normcase(os.path.abspath(gen["anchors"][0]))]
        refs = [FakeFile(p) for p in refs_paths]
        print(f"主路线 · 双锚融合 · seed {seed}\n  锚: " +
              ", ".join(os.path.basename(p) for p in refs_paths) + f"\n  句: {text}")
        audio, sr = synth(refs_paths[0], pt, text, refs=refs, seed=seed,
                          top_p=gen["top_p"], temperature=gen["temperature"])
        audio = promote(audio, sr)
        sf.write(a.out, audio, sr)
    else:
        shift = a.shift if a.shift is not None else alt["shift"]
        ref = alt["anchor"]
        pt = texts[os.path.normcase(os.path.abspath(ref))]
        hot_text = text if a.text else alt["text"]
        print(f"备用路线 · WORLD 修音 +{shift} 半音\n  锚: {os.path.basename(ref)}\n  句: {hot_text}")
        audio, sr = synth(ref, pt, hot_text, refs=None, seed=seed,
                          top_p=alt["top_p"], temperature=alt["temperature"])
        raw = os.path.join(tmp, "hot_raw.wav")
        os.makedirs(tmp, exist_ok=True)
        sf.write(raw, audio, sr)
        world_shift(raw, a.out + ".tmp.wav", shift)
        y, sr2 = sf.read(a.out + ".tmp.wav", dtype="float32", always_2d=True)
        sf.write(a.out, promote(y.mean(1), sr2), sr2)
        os.remove(a.out + ".tmp.wav")

    from audio_metrics import measure
    m = measure(a.out)
    print(f"\n→ {a.out}\n  前30% {m['head']}Hz · 全句 {m['med']}Hz · 起落 {m['drop']:+.1f}st · "
          f"八度乱跳 {m['jump']}% · 周期度 {m['per']:.2f} · 包络峰 {m['env_peak']}Hz · {m['dur']}s")
    print("  定版基线：主路线 617/605/+0.3st/19%/0.87｜备用 618/548/+2.1st/41%/0.52")
    return m


if __name__ == "__main__":
    main()
