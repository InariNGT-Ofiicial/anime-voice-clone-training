# -*- coding: utf-8 -*-
"""重念语录：用重建训练集重训的 kurumi_v3 重跑丁蟹 / 李大霄 18 条。

与 v1 的三处差别：
  1. 权重换成 kurumi_v3（训练集 157 条 / 8.2 分钟 → 291 条 / 17.9 分钟，
     句末带标点 2.5% → 91.4%，句尾自然衰减 −15.3 → −32.0dB）
  2. **只合成，不拼接**：每句原样落到 _parts_v3/，不剪首尾、不补气口、不压峰值
  3. seed 记录按 (qid, lang, idx) 覆盖写，不再整批冲掉

语速闸门与 v1 同一口径（3.0–6.8 字/秒），同 seed 序列，便于逐句 A/B。
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = r"D:/AI-Voice/02_GPT-SoVITS"
PRESETS = os.path.join(HERE, "tone_presets.json")

OUT = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语录复刻"
PARTS = os.path.join(OUT, "_parts_v3")

QUOTES = [
    ("dingxie", "丁蟹", "《大时代》(1992) 法庭自辩 / 天台", "hot", [
        ("人善人欺天不欺，人恶人怕天不怕。",
         "善人は人に欺かれても天は欺かない。悪人は人に恐れられても天は恐れない。"),
        ("我打死人，但我没做错。",
         "人を殺したんだ。だが、俺は間違っていない。"),
        ("这件事的重点不是我有没杀人，是浪子回头金不换。",
         "大事なのは人を殺したかどうかじゃない。改心すれば、金に代えがたいんだ。"),
        ("别怕，是技术性调整，别怕！",
         "怖がるな、これは技術的な調整だ、怖がるな！"),
        ("十八年后又是一条好汉！",
         "十八年後、またいい男になってやる！"),
    ]),
    ("lidaxiao", "李大霄", "2016-09-13 微博紧急视频（与水皮通话）", "hot", [
        ("国家队在这里，不要慌，不要慌！",
         "国家隊はここにいる。慌てるな、慌てるな！"),
        ("先救香港，再救内地，放心吧！",
         "まず香港を救って、それから内地だ。安心しろ！"),
        ("先救香港起来之后，内地没问题，三千点能守住！",
         "まず香港が立ち直れば、内地は問題ない。三千ポイントは守れる！"),
        ("你们听我的，准没错！",
         "俺の言うことを聞けば、間違いない！"),
    ]),
]

CPS_LO, CPS_HI = 3.0, 6.8
SEEDS = (7, 31, 17, 53, 91, 5, 23, 41)


def load_presets():
    return {p["name"]: p for p in json.load(open(PRESETS, encoding="utf-8"))}


def core_dur(x, sr, th_ratio=0.008):
    e = np.abs(x)
    if e.size == 0:
        return 0.0
    idx = np.where(e > max(e.max() * th_ratio, 1e-4))[0]
    return (idx[-1] - idx[0]) / sr if idx.size > 2 else 0.0


def pick_weights(exp):
    sov = sorted((p for p in os.listdir(os.path.join(ROOT, "SoVITS_weights_v2"))
                  if p.startswith(exp + "_e") and p.endswith(".pth")),
                 key=lambda p: (int(re.search(r"_e(\d+)_", p).group(1)),
                                int(re.search(r"_s(\d+)", p).group(1))))
    gpt = sorted((p for p in os.listdir(os.path.join(ROOT, "GPT_weights_v2"))
                  if p.startswith(exp + "-e") and p.endswith(".ckpt")),
                 key=lambda p: int(re.search(r"-e(\d+)\.", p).group(1)))
    if not sov or not gpt:
        raise SystemExit(f"找不到 {exp} 权重")
    # SoVITS 取 s 迭代最多那一档；GPT 取最后（e 最大）
    return (os.path.join(ROOT, "SoVITS_weights_v2", sov[-1]),
            os.path.join(ROOT, "GPT_weights_v2", gpt[-1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="kurumi_v3")
    ap.add_argument("--lang", choices=["zh", "ja", "both"], default="both")
    ap.add_argument("--preset", default="hot")
    a = ap.parse_args()

    os.makedirs(PARTS, exist_ok=True)
    P = load_presets()
    pr = P[a.preset]
    anchor, prompt = pr["path"], pr["text"]
    print(f"语气档 {a.preset}｜锚 {os.path.basename(anchor)}｜{pr.get('f0_med',0):.0f}Hz")

    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    import torch
    from GPT_SoVITS.inference_webui import (change_gpt_weights, change_sovits_weights,
                                            get_tts_wav)
    from tools.i18n.i18n import I18nAuto
    i18n = I18nAuto()

    sov, gpt = pick_weights(a.exp)
    change_gpt_weights(gpt_path=gpt)
    change_sovits_weights(sovits_path=sov)
    print(f"权重 {os.path.basename(sov)} / {os.path.basename(gpt)}\n", flush=True)

    langs = ["zh", "ja"] if a.lang == "both" else [a.lang]
    cps_rec = {}
    for qid, who, src, tone, lines in QUOTES:
        print(f"[{who}] {src}")
        for lk in langs:
            li = 0 if lk == "zh" else 1
            lang = i18n("日文" if lk == "ja" else "中文")
            for i, ln in enumerate(lines, 1):
                text = ln[li]
                n = len(text)
                best, best_score, best_seed = None, 1e9, None
                for seed in SEEDS:
                    try:
                        torch.manual_seed(seed)
                        gen = list(get_tts_wav(ref_wav_path=anchor, prompt_text=prompt,
                                               prompt_language=i18n("日文"), text=text,
                                               text_language=lang, top_p=1, temperature=1))
                        sr, audio = gen[-1]
                    except Exception as e:
                        print(f"    {qid}#{i} seed{seed} 失败 {type(e).__name__}: {e}", flush=True)
                        continue
                    x = np.asarray(audio)
                    if np.issubdtype(x.dtype, np.integer):
                        x = x.astype(np.float32) / 32768.0
                    cps = n / max(core_dur(x, sr), 1e-6)
                    score = 0.0 if CPS_LO <= cps <= CPS_HI else min(abs(cps - CPS_LO),
                                                                    abs(cps - CPS_HI))
                    if score < best_score:
                        best, best_score, best_seed = (x, sr), score, seed
                    if score == 0.0:
                        break
                if best is None:
                    print(f"    {qid}#{i} 全部 seed 失败", flush=True)
                    continue
                x, sr = best
                # 文件命名与 v1 的 _parts 一致（lang_qid_idx），只是目录换到 _parts_v3
                p = os.path.join(PARTS, f"{lk}_{qid}_{i:02d}.wav")
                sf.write(p, x, sr)          # 原样写，不动一个采样
                cd = core_dur(x, sr)
                cps = n / max(cd, 1e-6)
                ok = "OK " if CPS_LO <= cps <= CPS_HI else "!! "
                print(f"    {ok}{qid}#{i} {len(x)/sr:5.2f}s 有效{cd:5.2f}s {cps:4.1f}字/s "
                      f"峰值{np.abs(x).max():.2f} seed{best_seed}  {text[:22]}", flush=True)
                cps_rec[f"{lk}|{qid}|{i}"] = dict(
                    qid=qid, lang=lk, idx=i, text=text, seed=best_seed,
                    wav=p, dur=round(len(x) / sr, 3), core=round(cd, 3),
                    cps=round(cps, 2), ok=bool(CPS_LO <= cps <= CPS_HI),
                    exp=a.exp, sov=os.path.basename(sov), gpt=os.path.basename(gpt),
                    anchor=os.path.basename(anchor), preset=a.preset)
        print(flush=True)

    jp = os.path.join(OUT, f"_cps_{a.exp}.json")
    json.dump(cps_rec, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"→ {jp}（{len(cps_rec)} 条）")
    bad = [k for k, v in cps_rec.items() if not v["ok"]]
    print(f"语速越界 {len(bad)} 条" + ("：" + ", ".join(bad) if bad else ""))


if __name__ == "__main__":
    main()
