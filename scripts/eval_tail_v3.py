# -*- coding: utf-8 -*-
"""验收：模型现在会不会「把最后一个字说完」。

主人反复听到的「裁切感」，落到可测量的层面就是两个问题：
  1. 末尾的能量是**自然衰减**还是**突然归零**
  2. 文本最后 2~3 个字到底**有没有被念出来**（ASR 回检）

对同一批未见文本、同一参考音频，分别用旧权重（kurumi_v2）和新权重（kurumi_v3）合成，
两组只差模型，别的全一样。
"""
import argparse
import glob
import io
import json
import os
import re
import sys

import numpy as np
import soundfile as sf

ROOT = r"D:/AI-Voice/02_GPT-SoVITS"
BASE = r"D:/WorkData/2026-10-19-03-29-21"
TS = os.path.join(BASE, "_full/out/ts/train.list")
OUT_ROOT = os.path.join(BASE, "out", "句尾验收")

TEXTS = [
    "今日は少しだけ、相場が落ち着いている。",
    "このまま持ち続けていいのか、正直わからない。",
    "損切りは怖いけど、ここで決断するしかない。",
    "明日の朝には、たぶん全部終わってる。",
    "私は絶対に、負けるわけにはいかないんだ。",
    "チャートを見ていると、時間があっという間に過ぎる。",
    "もう一度だけ、やり直せるとしたら。",
    "誰にも言えないけど、ずっと怯えていた。",
    "数字が動くたびに、心臓が鳴るのがわかる。",
    "これで本当に、終わりにできるんだね。",
]


def tail_metrics(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.ndim > 1:
        x = x.mean(1)
    n = int(0.005 * sr)
    k = len(x) // n
    r = np.sqrt((x[:k * n].reshape(k, n) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(r + 1e-12)
    peak = db.max()
    last50 = 20 * np.log10(np.sqrt((x[-int(0.05 * sr):] ** 2).mean()) + 1e-12)
    # 尾部从峰值掉到 -30dB 用了多久（越短越像被掐断）
    thr = peak - 30
    idx = len(db) - 1
    while idx > 0 and db[idx] < thr:
        idx -= 1
    fall = (len(db) - 1 - idx) * 0.005
    return dict(dur=len(x) / sr, peak=float(peak), last50=float(last50),
                fall=float(fall), end_rel=float(db[-1] - peak))


def norm(s):
    return re.sub(r"[\s。、，！？!?…「」『』（）()]", "", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_ROOT)
    a = ap.parse_args()

    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    from GPT_SoVITS.inference_webui import (change_gpt_weights, change_sovits_weights,
                                            get_tts_wav)
    from tools.i18n.i18n import I18nAuto
    i18n = I18nAuto()

    # 参考音频：固定一条 4.5~7s 的训练片段
    rows = [l.strip().split("|") for l in io.open(TS, encoding="utf-8") if l.strip()]
    refs = [r for r in rows if 4.5 <= sf.info(r[0]).duration <= 7.0]
    ref = refs[0]

    models = {}
    for exp in ("kurumi_v2", "kurumi_v3"):
        sv = sorted(glob.glob(os.path.join(ROOT, "SoVITS_weights_v2", exp + "_e*_s*.pth")))
        gp = sorted(glob.glob(os.path.join(ROOT, "GPT_weights_v2", exp + "-e*.ckpt")))
        if sv and gp:
            # 取最新一个（epoch 最大）
            def ep(p):
                m = re.search(r"_e(\d+)_", os.path.basename(p)) or re.search(r"-e(\d+)\.", os.path.basename(p))
                return int(m.group(1)) if m else 0
            models[exp] = (max(sv, key=ep), max(gp, key=ep))
    for k, v in models.items():
        print(f"{k}: {os.path.basename(v[0])} + {os.path.basename(v[1])}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    results = {}
    for exp, (sv, gp) in models.items():
        d = os.path.join(a.out, exp)
        os.makedirs(d, exist_ok=True)
        change_gpt_weights(gpt_path=gp)
        change_sovits_weights(sovits_path=sv)
        rows_out = []
        for i, t in enumerate(TEXTS, 1):
            p = os.path.join(d, f"{i:02d}.wav")
            try:
                gen = list(get_tts_wav(ref_wav_path=ref[0], prompt_text=ref[3],
                                       prompt_language=i18n("日文"), text=t,
                                       text_language=i18n("日文"), top_p=1, temperature=1))
                sr, audio = gen[-1]
                sf.write(p, audio, sr)
                m = tail_metrics(p)
                rows_out.append(dict(no=i, text=t, wav=p, **m))
                print(f"  {exp} {i:2d} {m['dur']:5.2f}s 尾50ms {m['last50']:6.1f}dBFS "
                      f"衰减{m['fall']*1000:4.0f}ms", flush=True)
            except Exception as e:
                print(f"  {exp} {i:2d} 失败 {type(e).__name__}: {e}", flush=True)
        results[exp] = rows_out

    # ASR 回检最后几个字
    sys.path.insert(0, os.path.join(BASE, "anime-lines"))
    import anime_lines as AL
    AL._ensure_cuda_dlls()
    from faster_whisper import WhisperModel
    wm = WhisperModel(AL.find_whisper_model(None), device="cuda", compute_type="int8_float16")
    for exp, rs in results.items():
        for r in rs:
            segs, _ = wm.transcribe(r["wav"], language="ja", beam_size=5, vad_filter=False)
            txt = norm("".join(s.text for s in segs))
            tgt = norm(r["text"])
            r["asr"] = txt
            r["tail3"] = tgt[-3:] in txt            # 最后三个字有没有念出来
            r["char_ok"] = sum(1 for c in tgt if c in txt) / max(1, len(tgt))

    print("\n=== 汇总 ===")
    for exp, rs in results.items():
        if not rs:
            continue
        last50 = np.array([r["last50"] for r in rs])
        fall = np.array([r["fall"] for r in rs]) * 1000
        t3 = np.mean([r["tail3"] for r in rs]) * 100
        cu = np.mean([r["char_ok"] for r in rs]) * 100
        print(f"{exp}: 句数 {len(rs)}  尾 50ms 电平中位 {np.median(last50):.1f}dBFS  "
              f"衰减中位 {np.median(fall):.0f}ms  末三字念出率 {t3:.0f}%  字重合 {cu:.0f}%")

    json.dump(results, open(os.path.join(a.out, "result.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("已写", os.path.join(a.out, "result.json"))


if __name__ == "__main__":
    main()
