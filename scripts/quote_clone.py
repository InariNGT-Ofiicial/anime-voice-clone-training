# -*- coding: utf-8 -*-
"""语录复刻：让久留美念丁蟹 / 李大霄的名场面。

为什么逐句合成：实测长句会被截断——
  「别怕，是技术性调整，别怕。人善人欺天不欺，人恶人怕天不怕。」26 字只出 2.90s，
  ASR 只转出前半句，后半句整段消失。
所以每段语录按「一口气」拆成短句，逐句合成，句间留气口再拼。

语言两条线：
  zh = 原文（跨语种，实测带明显日语腔，ASR 判语言中文仅 0.47、日语 0.41）
  ja = 日语意译（模型能力内，音色与发音都稳）
两条都产出，用户听感决定；指标见 eval_multilang.py。

语气档：丁蟹用 hot（癫狂理直气壮），李大霄用 hot（权威喊话、反复强调）。
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = r"D:/AI-Voice/02_GPT-SoVITS"
PRESETS = os.path.join(HERE, "tone_presets.json")

OUT = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语录复刻"

# 语录库：(id, 说话人, 出处, 语气档, [(中文原文, 日语意译), ...])
# 中文原文尽量贴原话；丁蟹原为粤语，这里用普通话书面近似（TTS 喂粤语字会读歪）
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
        ("你们听我的，准没错！",   # 原话「听我的，没错」只有 6 字，两版模型都念不住
         "俺の言うことを聞けば、間違いない！"),
    ]),
]

GAP = 0.32  # 句间气口（0.22 太短，ASR 会把两句粘成一句）


def load_presets():
    return {p["name"]: p for p in json.load(open(PRESETS, encoding="utf-8"))}


# 语速闸门：字/秒。低于下限 = 拖沓/没说完，高于上限 = 吞字。
# 用实测校准过（中文 3.5~5.5 正常，>7 必吞；日语 4~5.5 正常，>8 必吞）。
CPS_LO, CPS_HI = 3.0, 6.8
SEEDS = (7, 31, 17, 53, 91, 5, 23, 41)


def core_dur(x, sr, th_ratio=0.008):
    """掐掉首尾静音后的有效时长——比全长可靠（0.86s 里只有 0.32s 有声就是废的）"""
    e = np.abs(x)
    if e.size == 0:
        return 0.0
    idx = np.where(e > max(e.max() * th_ratio, 1e-4))[0]
    return (idx[-1] - idx[0]) / sr if idx.size > 2 else 0.0


def synth_batch(jobs, anchor_path, prompt_text, lang_key, tag):
    """jobs = [(id, idx, text)]；逐句合成，过不了语速闸门就换 seed。"""
    import torch
    from GPT_SoVITS.inference_webui import change_gpt_weights, change_sovits_weights, get_tts_wav
    from tools.i18n.i18n import I18nAuto
    i18n = I18nAuto()
    lang = i18n("日文" if lang_key == "ja" else "中文")
    d = os.path.join(OUT, "_parts")
    os.makedirs(d, exist_ok=True)
    got, log = {}, []
    for qid, i, text in jobs:
        n = len(text)
        best, best_score, best_seed = None, 1e9, None
        for seed in SEEDS:
            try:
                torch.manual_seed(seed)
                gen = list(get_tts_wav(ref_wav_path=anchor_path, prompt_text=prompt_text,
                                       prompt_language=i18n("日文"), text=text,
                                       text_language=lang, top_p=1, temperature=1))
                sr, audio = gen[-1]
            except Exception as e:
                print(f"    {qid}#{i+1} seed{seed} 失败 {type(e).__name__}: {e}", flush=True)
                continue
            x = np.asarray(audio)
            if np.issubdtype(x.dtype, np.integer):
                x = x.astype(np.float32) / 32768.0
            cd = core_dur(x, sr)
            cps = n / max(cd, 1e-6)
            # 偏离合格区间多少，越小越好
            score = 0.0 if CPS_LO <= cps <= CPS_HI else min(abs(cps - CPS_LO), abs(cps - CPS_HI))
            if score < best_score:
                best, best_score, best_seed = (x, sr), score, seed
            if score == 0.0:
                break
        if best is None:
            print(f"    {qid}#{i+1} 全部 seed 失败，跳过", flush=True)
            continue
        x, sr = best
        p = os.path.join(d, f"{tag}_{qid}_{i+1:02d}.wav")
        sf.write(p, x, sr)
        cps = n / max(core_dur(x, sr), 1e-6)
        ok = "OK " if CPS_LO <= cps <= CPS_HI else "!! "
        print(f"    {ok}{qid}#{i+1} {len(x)/sr:5.2f}s {cps:4.1f}字/s seed{best_seed}  {text[:24]}", flush=True)
        got[(qid, i)] = p
        log.append(dict(qid=qid, idx=i, text=text, seed=best_seed, dur=round(len(x) / sr, 2),
                        core=round(core_dur(x, sr), 2), cps=round(cps, 2),
                        ok=bool(CPS_LO <= cps <= CPS_HI)))
    # 追加而不是覆盖：一跑里 zh/ja 各有两条语录，各调一次；覆盖会让前一批丢失
    # （之前就是这样把 dingxie 的 seed/语速记录弄丢的）
    jp = os.path.join(OUT, f"_cps_{tag}.json")
    old = []
    if os.path.exists(jp):
        try:
            old = json.load(open(jp, encoding="utf-8"))
        except Exception:
            old = []
    keep = [r for r in old if (r["qid"], r["idx"]) not in {(r2["qid"], r2["idx"]) for r2 in log}]
    json.dump(keep + log, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return got


def stitch(paths, out_path, gap=GAP):
    """拼接 + 句间气口 + 统一峰值"""
    segs = []
    sr_ref = None
    for p in paths:
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        x = x.mean(1)
        if sr_ref is None:
            sr_ref = sr
        elif sr != sr_ref:
            import librosa
            x = librosa.resample(x, orig_sr=sr, target_sr=sr_ref)
        # 掐掉两端静音（合成常带 100~200ms 空白，叠加起来会拖）
        # 阈值放宽到 0.008 并多留 60ms 尾巴：0.02 会把「放心吧」这种弱收尾整段切掉
        e = np.abs(x)
        th = max(e.max() * 0.008, 1e-4)
        idx = np.where(e > th)[0]
        if idx.size > sr_ref // 10:
            x = x[max(0, idx[0] - int(0.02 * sr_ref)): idx[-1] + int(0.06 * sr_ref)]
        segs.append(x)
    gapx = np.zeros(int(gap * sr_ref), dtype=np.float32)
    y = segs[0]
    for s in segs[1:]:
        y = np.concatenate([y, gapx, s])
    peak = float(np.max(np.abs(y))) + 1e-9
    y = (y / peak * 0.89).astype(np.float32)
    n = int(0.005 * sr_ref)
    y[:n] *= np.linspace(0, 1, n)
    y[-n:] *= np.linspace(1, 0, n)
    sf.write(out_path, y, sr_ref)
    return out_path, len(y) / sr_ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["zh", "ja", "both"], default="both")
    ap.add_argument("--preset", default="hot")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    P = load_presets()
    pr = P[a.preset]
    anchor = pr["path"]
    prompt = pr["text"]
    print(f"语气档 {a.preset}｜锚 {os.path.basename(anchor)}｜{pr.get('f0_med', 0):.0f}Hz")

    os.chdir(ROOT)
    import torch  # noqa: F401
    from GPT_SoVITS.inference_webui import change_gpt_weights, change_sovits_weights
    import glob, re
    sov = sorted(glob.glob(os.path.join(ROOT, "SoVITS_weights_v2", "kurumi_v2*.pth")),
                 key=lambda p: int(re.findall(r"_e(\d+)", p)[-1]))[-1]
    gpt = sorted(glob.glob(os.path.join(ROOT, "GPT_weights_v2", "kurumi_v2*.ckpt")),
                 key=lambda p: int(re.findall(r"-e(\d+)", p)[-1]))[-1]
    change_gpt_weights(gpt_path=gpt)
    change_sovits_weights(sovits_path=sov)
    print(f"权重 {os.path.basename(sov)} / {os.path.basename(gpt)}\n")

    langs = ["zh", "ja"] if a.lang == "both" else [a.lang]
    meta = []
    for qid, who, src, tone, lines in QUOTES:
        print(f"[{who}] {src}")
        for lk in langs:
            li = 0 if lk == "zh" else 1
            jobs = [(qid, i, ln[li]) for i, ln in enumerate(lines)]
            got = synth_batch(jobs, anchor, prompt, lk, lk)
            order = [got[(qid, i)] for i in range(len(lines)) if (qid, i) in got]
            if not order:
                continue
            dst = os.path.join(OUT, f"{qid}_{lk}.wav")
            p, dur = stitch(order, dst)
            print(f"  → {os.path.basename(p)}  {dur:.2f}s\n", flush=True)
            meta.append(dict(id=qid, who=who, source=src, tone=a.preset, lang=lk,
                             file=os.path.basename(p), dur=round(dur, 2),
                             lines=[ln[li] for ln in lines],
                             lines_zh=[ln[0] for ln in lines],
                             lines_ja=[ln[1] for ln in lines]))

    json.dump(meta, open(os.path.join(OUT, "quotes.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("→", os.path.join(OUT, "quotes.json"))


if __name__ == "__main__":
    main()
