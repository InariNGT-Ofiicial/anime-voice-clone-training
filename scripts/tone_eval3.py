# -*- coding: utf-8 -*-
"""语气可控性实测 v3：参考锚从现场扫描结果读，不走中间表。

对照组设计（每组 2~3 seed，用来区分效应与随机波动）：
  A 换参考锚（calm / hot / shout）
  B 多参考融合（calm 主 + hot、shout 辅，File 对象）
  D ref_free（不锁参考，纯文本驱动）
  T 换文本（参考固定 calm）
"""
import argparse
import csv
import json
import os
import sys
import warnings

import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore")

ROOT = r"D:/AI-Voice/02_GPT-SoVITS"
HERE = os.path.dirname(os.path.abspath(__file__))
SOVITS_DIR = os.path.join(ROOT, "SoVITS_weights_v2")
GPT_DIR = os.path.join(ROOT, "GPT_weights_v2")

TEXTS = {
    "Q": "え、ちょっと待って。今なんて言ったの？",
    "C": "もう無理…全部なくなっちゃった…",
    "S": "大丈夫、まだ取り返せる。落ち着け、私。",
}


class RefFile:
    def __init__(self, p):
        self.name = p


def pick_weights():
    import re
    sov = [f for f in os.listdir(SOVITS_DIR) if f.startswith("kurumi_v2") and f.endswith(".pth")]
    gpt = [f for f in os.listdir(GPT_DIR) if f.startswith("kurumi_v2")]
    if not sov or not gpt:
        raise SystemExit("找不到 kurumi_v2 权重")

    def ep(n):
        m = re.findall(r"[_-][es]?(\d+)", n)
        return int(m[-1]) if m else -1
    sov.sort(key=ep)
    gpt.sort(key=ep)
    return os.path.join(SOVITS_DIR, sov[-1]), os.path.join(GPT_DIR, gpt[-1])


def probe(path):
    import librosa
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    f0 = librosa.yin(x, fmin=90, fmax=800, sr=16000, frame_length=1024, hop_length=160)
    rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=160)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    ok = np.isfinite(f0) & (f0 > 90) & (f0 < 800) & (rms > np.percentile(rms, 25))
    f = f0[ok]
    if len(f) < 8:
        return None
    p10, p90 = np.percentile(f, 10), np.percentile(f, 90)
    rn = rms / (rms.max() + 1e-9)
    k = max(1, len(f0) // 4)
    tail, head = f0[-k:], (f0[k:2 * k] if len(f0) > 2 * k else f0[:k])
    tail = tail[np.isfinite(tail) & (tail > 90) & (tail < 800)]
    head = head[np.isfinite(head) & (head > 90) & (head < 800)]
    rise = float(12 * np.log2(np.median(tail) / np.median(head))) if len(tail) and len(head) else 0.0
    return dict(f0_med=float(np.median(f)), f0_p90=float(p90),
                span_st=float(12 * np.log2(p90 / max(p10, 1e-6))),
                e_var=float(np.std(rn) / (np.mean(rn) + 1e-9)), tail_rise_st=rise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", default=os.path.join(HERE, "tone_anchors.json"))
    ap.add_argument("--out", default=r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语气实测v3")
    a = ap.parse_args()

    anchors = json.load(open(a.anchors, encoding="utf-8"))
    for k, v in anchors.items():
        print(f"[锚·{k:5s}] {os.path.basename(v['path']):22s} {v['dur']:4.2f}s "
              f"f0={v['f0_med']:5.0f}Hz span={v['span_st']:5.1f}st", flush=True)

    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    import torch
    from GPT_SoVITS.inference_webui import change_gpt_weights, change_sovits_weights, get_tts_wav
    from tools.i18n.i18n import I18nAuto
    i18n = I18nAuto()

    sovits, gpt = pick_weights()
    change_gpt_weights(gpt_path=gpt)
    change_sovits_weights(sovits_path=sovits)
    os.makedirs(a.out, exist_ok=True)

    SEEDS = [7, 17, 27]
    cases = []
    for rkey in ("calm", "hot", "shout"):
        for sd in SEEDS:
            cases.append(dict(group="A", name=f"A_C_{rkey}_s{sd}", text=TEXTS["C"],
                              ref=rkey, seed=sd, kwargs=dict(top_p=1, temperature=1)))
    for sd in SEEDS[:2]:
        cases.append(dict(group="B", name=f"B_C_fusion_s{sd}", text=TEXTS["C"], ref="calm", seed=sd,
                          kwargs=dict(top_p=1, temperature=1,
                                      inp_refs=[RefFile(anchors["hot"]["path"]),
                                                RefFile(anchors["shout"]["path"])])))
    for sd in SEEDS[:2]:
        cases.append(dict(group="D", name=f"D_C_reffree_s{sd}", text=TEXTS["C"], ref="calm", seed=sd,
                          kwargs=dict(top_p=1, temperature=1, ref_free=True)))
    for tkey in ("Q", "S"):
        cases.append(dict(group="T", name=f"T_{tkey}_calm_s7", text=TEXTS[tkey], ref="calm", seed=7,
                          kwargs=dict(top_p=1, temperature=1)))

    rows = []
    for i, c in enumerate(cases, 1):
        r = anchors[c["ref"]]
        try:
            torch.manual_seed(c["seed"])
            torch.cuda.manual_seed_all(c["seed"])
            gen = list(get_tts_wav(
                ref_wav_path=r["path"], prompt_text=r["text"],
                prompt_language=i18n("日文"), text=c["text"], text_language=i18n("日文"),
                **c["kwargs"]))
            sr, audio = gen[-1]
            p = os.path.join(a.out, c["name"] + ".wav")
            sf.write(p, audio, sr)
            m = probe(p)
            dur = len(audio) / sr
            if not m:
                raise RuntimeError("F0 帧不足")
            rows.append(dict(group=c["group"], name=c["name"], text=c["text"], ref=c["ref"],
                             seed=c["seed"], dur=round(dur, 2),
                             cps=round(len(c["text"]) / dur, 2), **m))
            print(f"  {i:2d}/{len(cases)} {c['name']:20s} {dur:5.2f}s f0={m['f0_med']:5.0f} "
                  f"p90={m['f0_p90']:5.0f} span={m['span_st']:5.1f} cps={len(c['text'])/dur:5.2f} "
                  f"rise={m['tail_rise_st']:+5.1f}", flush=True)
        except Exception as e:
            print(f"  {i:2d}/{len(cases)} {c['name']} 失败 {type(e).__name__}: {e}", flush=True)

    cols = ["group", "name", "text", "ref", "seed", "dur", "cps", "f0_med", "f0_p90",
            "span_st", "e_var", "tail_rise_st"]
    with open(os.path.join(a.out, "tone_eval.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    print("\n=== 组内均值 ± 标准差 ===")
    print(f"{'组':20s} {'f0':>13s} {'span':>13s} {'cps':>13s} {'rise':>13s}")
    base = None
    for g in ("A_C_calm", "A_C_hot", "A_C_shout", "B_C_fusion", "D_C_reffree"):
        b = [r for r in rows if r["name"].startswith(g)]
        if not b:
            continue
        st = {k: (np.mean([r[k] for r in b]), np.std([r[k] for r in b]))
              for k in ("f0_med", "span_st", "cps", "tail_rise_st")}
        if g == "A_C_calm":
            base = st
        d = ""
        if base and g != "A_C_calm":
            d = f"   Δf0={st['f0_med'][0]-base['f0_med'][0]:+5.0f} Δspan={st['span_st'][0]-base['span_st'][0]:+5.1f}"
        print(f"{g:20s} {st['f0_med'][0]:6.0f}±{st['f0_med'][1]:4.0f} "
              f"{st['span_st'][0]:6.1f}±{st['span_st'][1]:4.1f} "
              f"{st['cps'][0]:6.2f}±{st['cps'][1]:4.2f} "
              f"{st['tail_rise_st'][0]:+6.1f}±{st['tail_rise_st'][1]:4.1f}{d}")
    print("\n=== 文本效应（参考均为 calm，seed=7） ===")
    for tkey in TEXTS:
        nm = f"A_C_calm_s7" if tkey == "C" else f"T_{tkey}_calm_s7"
        b = [r for r in rows if r["name"] == nm]
        if b:
            r = b[0]
            print(f"  {tkey} f0={r['f0_med']:5.0f} span={r['span_st']:5.1f} "
                  f"cps={r['cps']:5.2f} rise={r['tail_rise_st']:+5.1f} | {TEXTS[tkey]}")
    print(f"\n[完成] {len(rows)}/{len(cases)} → {a.out}")


if __name__ == "__main__":
    main()
