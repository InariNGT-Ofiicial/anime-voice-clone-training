# -*- coding: utf-8 -*-
"""从训练集挑出 5 档语气锚，用同一句文本各合成一遍，做直接对照。

五档按「音高基线 × 动态范围」排列，覆盖久留美的表演跨度（平静叙述 → 崩溃）。
输出 tone_presets.json + 对照试听页。
"""
import argparse
import csv
import glob
import html
import json
import os
import sys
import warnings

import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore")

ROOT = r"D:/AI-Voice/02_GPT-SoVITS"
TRAINSET = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_干声_3ep/trainset"
SOVITS_DIR = os.path.join(ROOT, "SoVITS_weights_v2")
GPT_DIR = os.path.join(ROOT, "GPT_weights_v2")

# 一句中性的叙事句，既能平静说也能崩溃说
TARGET = "FXは危険だって、みんな言ってたのに。"
TARGET_CN = "明明大家都说 FX 很危险。"

LEVELS = [
    ("calm", "平静陈述", "旁白、日记体、心里话", dict(span="min", f0="mid")),
    ("daily", "日常对话", "正常交流、问答", dict(span="low", f0="mid")),
    ("tense", "紧张压低", "盯盘、算钱、隐忍", dict(span="mid", f0="low")),
    ("hot", "激动陈情", "争辩、说服、上头", dict(span="max", f0="midhigh")),
    ("shout", "崩溃尖叫", "爆仓、追悔、失控", dict(span="high", f0="max")),
]


def feat(path):
    import librosa
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    dur = len(x) / sr
    if sr != 16000:
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    f0 = librosa.yin(x, fmin=90, fmax=800, sr=16000, frame_length=1024, hop_length=160)
    rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=160)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    ok = np.isfinite(f0) & (f0 > 90) & (f0 < 800) & (rms > np.percentile(rms, 25))
    f = f0[ok]
    if len(f) < 20:
        return None
    p10, p90 = np.percentile(f, 10), np.percentile(f, 90)
    rn = rms / (rms.max() + 1e-9)
    return dict(dur=dur, f0_med=float(np.median(f)), f0_p90=float(p90),
                span_st=float(12 * np.log2(p90 / max(p10, 1e-6))),
                e_var=float(np.std(rn) / (np.mean(rn) + 1e-9)))


def pick_weights():
    import re
    sov = [f for f in os.listdir(SOVITS_DIR) if f.startswith("kurumi_v2") and f.endswith(".pth")]
    gpt = [f for f in os.listdir(GPT_DIR) if f.startswith("kurumi_v2")]

    def ep(n):
        m = re.findall(r"[_-][es]?(\d+)", n)
        return int(m[-1]) if m else -1
    sov.sort(key=ep)
    gpt.sort(key=ep)
    return os.path.join(SOVITS_DIR, sov[-1]), os.path.join(GPT_DIR, gpt[-1])


def build_presets():
    texts = {}
    for line in open(os.path.join(TRAINSET, "train.list"), encoding="utf-8"):
        line = line.strip()
        if line:
            p, spk, lang, t = line.split("|", 3)
            texts[os.path.normcase(os.path.abspath(p))] = t

    cands = []
    for p in glob.glob(os.path.join(TRAINSET, "ep*", "*.wav")):
        if not 3.0 <= sf.info(p).duration <= 6.0:
            continue
        f = feat(p)
        t = texts.get(os.path.normcase(os.path.abspath(p)))
        if not f or not t:
            continue
        f.update(path=os.path.abspath(p), text=t, cps=len(t) / f["dur"],
                 ep=os.path.basename(os.path.dirname(p)))
        cands.append(f)

    f0s = np.array([c["f0_med"] for c in cands])
    spans = np.array([c["span_st"] for c in cands])
    med, hi = float(np.median(f0s)), float(np.percentile(f0s, 90))
    used, out = set(), []

    def take(cond, key, rev):
        pool = [c for c in cands if c["path"] not in used and cond(c)]
        if not pool:
            return None
        pool.sort(key=key, reverse=rev)
        c = pool[0]
        used.add(c["path"])
        return c

    rules = {
        # 平静：跨度最小，音高在中间带
        "calm": lambda c: c["span_st"] < 7 and abs(c["f0_med"] - med) < 60,
        # 日常：跨度和音高都接近整体中位（最"普通"的那条）
        "daily": lambda c: abs(c["span_st"] - np.median(spans)) < 1.5 and abs(c["f0_med"] - med) < 40,
        # 紧张：音高偏低 + 语速慢（压低声音算计）
        "tense": lambda c: c["f0_med"] < med - 10 and c["cps"] < np.median([x["cps"] for x in cands]),
        # 激动：跨度大但音高不极端
        "hot": lambda c: c["span_st"] > np.percentile(spans, 85) and c["f0_med"] < hi,
        # 崩溃：音高最高
        "shout": lambda c: c["f0_med"] >= hi,
    }
    sorter = {
        "calm": (lambda c: c["span_st"] + 3 * c["e_var"], False),
        "daily": (lambda c: abs(c["span_st"] - np.median(spans)) + abs(c["f0_med"] - med) / 20, False),
        "tense": (lambda c: c["f0_med"] - 40 * c["cps"], False),
        "hot": (lambda c: c["span_st"] * c["e_var"], True),
        "shout": (lambda c: c["f0_med"], True),
    }
    for name, label, scene, _ in LEVELS:
        key, rev = sorter[name]
        c = take(rules[name], key, rev)
        if not c:      # 放宽条件
            c = take(lambda _: True, key, rev)
        out.append(dict(name=name, label=label, scene=scene,
                        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()}))
    return out


def apply_shout_preset(presets):
    """shout 档改从 shout_preset.json（定版 F）取，别被重新挑锚覆盖掉。

    定版 = 双锚融合 + 短喊句 + seed 31，2026-10-20 由用户试听选定。
    没有定版文件时退回自动挑锚（单锚 + 统一叙事句 + seed 7），也就是会劈的那个版本。
    """
    fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shout_preset.json")
    if not os.path.exists(fp):
        print("!! 未找到 shout_preset.json，shout 档回退到自动挑锚（会劈）")
        return presets
    cfg = json.load(open(fp, encoding="utf-8"))
    g = cfg["primary"]
    for it in presets:
        if it["name"] == "shout":
            it["path"] = g["anchors"][0]
            it["anchors"] = g["anchors"]
            it["fusion"] = True
            it["seed"] = g["seed"]
            it["gen_text"] = g["text"]
            it["top_p"] = g["top_p"]
            it["temperature"] = g["temperature"]
            it["note"] = "定版配方（双锚融合 + 短喊句 + seed %d）" % g["seed"]
            # 用户试听时选定的原始波形（本次重跑会产出新的等价文件，这条留作对照）
            it["picked_wav"] = os.path.join(
                r"D:/WorkData/2026-10-19-03-29-21/out/久留美_shout修复", "定版_shout_F_主路线.wav")
    return presets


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
    p10, p90 = np.percentile(f, 10), np.percentile(f, 90)
    k = max(1, len(f0) // 4)
    tail, head = f0[-k:], (f0[k:2 * k] if len(f0) > 2 * k else f0[:k])
    tail = tail[np.isfinite(tail) & (tail > 90) & (tail < 800)]
    head = head[np.isfinite(head) & (head > 90) & (head < 800)]
    rise = float(12 * np.log2(np.median(tail) / np.median(head))) if len(tail) and len(head) else 0.0
    return dict(f0_med=float(np.median(f)), span_st=float(12 * np.log2(p90 / max(p10, 1e-6))),
                tail_rise_st=rise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语气锚")
    ap.add_argument("--json", default=r"D:/WorkData/2026-10-19-03-29-21/gpt-sovits-train/tone_presets.json")
    a = ap.parse_args()

    presets = apply_shout_preset(build_presets())
    print("五档语气锚（实测特征）：")
    for p in presets:
        print(f"  {p['name']:6s} {p['label']:5s} {p['dur']:.2f}s f0={p['f0_med']:5.0f} "
              f"span={p['span_st']:5.1f} cps={p['cps']:4.2f} | {p['text'][:26]}")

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

    print(f"\n目标文本：{TARGET}（shout 档用定版短喊句）\n")
    from gen_shout import FakeFile, pad_to
    tmp = os.path.join(a.out, "_anchor_pad")

    for i, p in enumerate(presets, 1):
        try:
            text = p.get("gen_text") or TARGET
            refs = None
            ref = p["path"]
            if p.get("anchors"):
                refs = [FakeFile(pad_to(q, tmp)) for q in p["anchors"]]
                ref = refs[0].name
            torch.manual_seed(p.get("seed", 7))
            gen = list(get_tts_wav(ref_wav_path=ref, prompt_text=p["text"],
                                   prompt_language=i18n("日文"), text=text,
                                   text_language=i18n("日文"),
                                   top_p=p.get("top_p", 1), temperature=p.get("temperature", 1),
                                   inp_refs=refs))
            sr, audio = gen[-1]
            fn = f"tone_{i}_{p['name']}.wav"
            sf.write(os.path.join(a.out, fn), audio, sr)
            m = probe(os.path.join(a.out, fn))
            p.update(gen_file=fn, gen_dur=round(len(audio) / sr, 2),
                     gen_f0=round(m["f0_med"], 1), gen_span=round(m["span_st"], 1),
                     gen_rise=round(m["tail_rise_st"], 1))
            print(f"  {p['name']:6s} → {len(audio)/sr:4.2f}s f0={m['f0_med']:5.0f} "
                  f"span={m['span_st']:5.1f} rise={m['tail_rise_st']:+5.1f}", flush=True)
        except Exception as e:
            p.update(gen_file="", error=f"{type(e).__name__}: {e}")
            print(f"  {p['name']} 失败 {e}", flush=True)

    json.dump(presets, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    write_html(a.out, presets)
    print(f"\n→ {a.json}\n→ {os.path.join(a.out, '语气锚对照.html')}")


def write_html(out, presets):
    def card(i, p):
        rel_ref = os.path.relpath(p["path"], out).replace(os.sep, "/")
        gen = f'<audio controls preload="none" src="{p["gen_file"]}"></audio>' if p.get("gen_file") else "<i>合成失败</i>"
        pk = p.get("picked_wav", "")
        pick = ""
        if pk and os.path.exists(pk):
            pick = ('<div><label>你选定并固化的那条（定版）</label>'
                    f'<audio controls preload="none" src="{os.path.relpath(pk, out).replace(os.sep, "/")}"></audio></div>')
        return f'''<div class="c">
<div class="hd"><b>{p["label"]}</b><span class="k">{p["name"]}</span>
<span class="sc">{p["scene"]}</span></div>
<div class="mt">锚：{p["dur"]:.2f}s · {p["f0_med"]:.0f}Hz · 跨度 {p["span_st"]:.1f}st　→　
合成：{p.get("gen_dur","-")}s · {p.get("gen_f0","-")}Hz · 跨度 {p.get("gen_span","-")}st · 句尾 {p.get("gen_rise","-"):+}st</div>
<div class="tx">{html.escape(p.get("gen_text") or TARGET)}<span class="nt">　（锚原文：{html.escape(p["text"])}）</span></div>
<div class="ab">
<div><label>锚（参考音频）</label><audio controls preload="none" src="{rel_ref}"></audio></div>
<div><label>用这个锚念同一句</label>{gen}</div>{pick}</div>
<div class="nt">{p.get("note","")}</div></div>'''

    body = "\n".join(card(i, p) for i, p in enumerate(presets, 1))
    doc = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>久留美 · 语气锚对照</title><style>
:root{{--bg:#0f1216;--card:#171c23;--line:#252c36;--tx:#e6ebf2;--dim:#8c99a8;--ac:#e0533d}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--tx);
font:14px/1.65 -apple-system,"Segoe UI","Yu Gothic UI",sans-serif;padding:30px 34px;max-width:980px}}
h1{{font-size:20px;margin:0 0 6px}}.sub{{color:var(--dim);font-size:12.5px;margin-bottom:22px;line-height:1.7}}
.c{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:13px 17px;margin-bottom:11px}}
.hd{{display:flex;align-items:baseline;gap:10px;margin-bottom:5px}}
.hd b{{font-size:15px;color:var(--ac)}}.k{{font-size:11px;color:var(--dim);
border:1px solid var(--line);border-radius:4px;padding:1px 6px}}
.sc{{font-size:11.5px;color:var(--dim);margin-left:auto}}
.mt{{font-size:11.5px;color:var(--dim);margin-bottom:7px}}
.tx{{font-size:12.5px;color:#b9c4d1;margin-bottom:9px}}
.ab{{display:flex;gap:22px;flex-wrap:wrap}}.ab>div{{flex:1;min-width:230px}}
label{{display:block;font-size:11px;color:var(--dim);margin-bottom:3px}}
audio{{width:100%;height:32px}}.nt{{font-size:11px;color:var(--dim);margin-top:7px}}
</style></head><body>
<h1>久留美 · 语气锚对照（五档）</h1>
<div class="sub">同一句「{TARGET}」（{TARGET_CN}），只换参考音频，其余参数固定（top_p=1, temperature=1, seed=7）。<br>
上行是锚本身（从训练集挑的真实台词），下行是用这个锚念出来的结果。数字为实测：音高中位 / 五度跨度 / 句尾走向。</div>
{body}
</body></html>"""
    open(os.path.join(out, "语气锚对照.html"), "w", encoding="utf-8").write(doc)


if __name__ == "__main__":
    main()
