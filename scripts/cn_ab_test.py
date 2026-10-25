# -*- coding: utf-8 -*-
"""中文路线对照：微调模型 vs 原版底模（zero-shot，靠参考音频传音色）。

背景：微调模型只用日语数据训过，中文是「硬念」，同音字错、短句吞。
底模 s2G2333k + s1bert25kh 的中日英能力完好，音色靠 ref_wav 传递
（此前验收：底模 zero-shot 声纹 0.678，微调 0.655，底模并不差）。

跑同一批中文句子，比 ASR 字准 + 声纹余弦，看哪条路真能交付中文。
"""
import os, sys, glob, json
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = r"D:/AI-Voice/02_GPT-SoVITS"
OUT = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语录复刻/_basemodel"

BASE_SOV = os.path.join(ROOT, "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth")
BASE_GPT = os.path.join(ROOT, "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained",
                        "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt")

ANCHOR = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_干声_3ep/trainset/ep01/久留美_0027.wav"
PROMPT = "失敗して自殺した人多いらしいし"

CASES = [
    ("long", "人善人欺天不欺，人恶人怕天不怕。"),
    ("rare", "这件事的重点不是我有没杀人，是浪子回头金不换。"),
    ("short", "听我的，没错！"),
    ("dxs", "先救香港，再救内地，放心吧！"),
]

CPS_LO, CPS_HI = 3.0, 6.8
SEEDS = (7, 31, 17)


def core_dur(x, sr, th=0.008):
    e = np.abs(x)
    idx = np.where(e > max(e.max() * th, 1e-4))[0]
    return (idx[-1] - idx[0]) / sr if idx.size > 2 else 0.0


def run(tag, sov, gpt):
    os.chdir(ROOT)
    import torch
    from GPT_SoVITS.inference_webui import change_gpt_weights, change_sovits_weights, get_tts_wav
    from tools.i18n.i18n import I18nAuto
    i18n = I18nAuto()
    change_gpt_weights(gpt_path=gpt)
    change_sovits_weights(sovits_path=sov)
    print(f"[{tag}] {os.path.basename(sov)} / {os.path.basename(gpt)}", flush=True)
    d = os.path.join(OUT, tag)
    os.makedirs(d, exist_ok=True)
    rows = []
    for cid, text in CASES:
        n = len(text)
        best, bs, bseed = None, 1e9, None
        for seed in SEEDS:
            torch.manual_seed(seed)
            gen = list(get_tts_wav(ref_wav_path=ANCHOR, prompt_text=PROMPT,
                                   prompt_language=i18n("日文"), text=text,
                                   text_language=i18n("中文"), top_p=1, temperature=1))
            sr, a = gen[-1]
            x = np.asarray(a)
            if np.issubdtype(x.dtype, np.integer):
                x = x.astype(np.float32) / 32768.0
            cps = n / max(core_dur(x, sr), 1e-6)
            sc = 0.0 if CPS_LO <= cps <= CPS_HI else min(abs(cps - CPS_LO), abs(cps - CPS_HI))
            if sc < bs:
                best, bs, bseed = (x, sr), sc, seed
            if sc == 0.0:
                break
        x, sr = best
        p = os.path.join(d, f"{cid}.wav")
        sf.write(p, x, sr)
        cps = n / max(core_dur(x, sr), 1e-6)
        print(f"   {cid:6s} {len(x)/sr:5.2f}s {cps:4.1f}字/s seed{bseed}  {text[:26]}", flush=True)
        rows.append(dict(id=cid, text=text, file=p, dur=round(len(x) / sr, 2),
                         cps=round(cps, 2), seed=bseed))
    json.dump(rows, open(os.path.join(OUT, f"{tag}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


def main():
    import re
    sov = sorted(glob.glob(os.path.join(ROOT, "SoVITS_weights_v2", "kurumi_v2*.pth")),
                 key=lambda p: int(re.findall(r"_e(\d+)", p)[-1]))[-1]
    gpt = sorted(glob.glob(os.path.join(ROOT, "GPT_weights_v2", "kurumi_v2*.ckpt")),
                 key=lambda p: int(re.findall(r"-e(\d+)", p)[-1]))[-1]
    assert os.path.isfile(BASE_GPT), BASE_GPT
    run("finetuned", sov, gpt)
    run("base", BASE_SOV, BASE_GPT)


if __name__ == "__main__":
    main()
