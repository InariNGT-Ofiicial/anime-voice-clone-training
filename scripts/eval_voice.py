# -*- coding: utf-8 -*-
"""验收：合成 20 句 + 试听页（路径按项目改 TRAINSET/ROOT）

用训练好的 kurumi_v2 权重合成 20 句，生成「原声 / 合成」对照试听页。

模型只加载一次（直接调 inference_webui.get_tts_wav），逐句合成。
"""
import argparse
import html
import os
import random
import sys

ROOT = r"D:/AI-Voice/02_GPT-SoVITS"
TRAINSET = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_干声_3ep/trainset"
SOVITS_DIR = os.path.join(ROOT, "SoVITS_weights_v2")
GPT_DIR = os.path.join(ROOT, "GPT_weights_v2")


def pick_weights():
    import re
    sov = [f for f in os.listdir(SOVITS_DIR) if f.startswith("kurumi_v2") and f.endswith(".pth")]
    gpt = [f for f in os.listdir(GPT_DIR) if f.startswith("kurumi_v2")]
    if not sov or not gpt:
        raise SystemExit("找不到 kurumi_v2 权重，先跑 train_kurumi.py")

    def ep(name):      # kurumi_v2_e8_s224.pth / kurumi_v2-e15.ckpt → 取最大 epoch
        m = re.findall(r"[_-][es]?(\d+)", name)
        return int(m[-1]) if m else -1
    sov.sort(key=ep)
    gpt.sort(key=ep)
    return os.path.join(SOVITS_DIR, sov[-1]), os.path.join(GPT_DIR, gpt[-1])


def load_rows():
    rows = []
    for line in open(os.path.join(TRAINSET, "train.list"), encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        p, spk, lang, text = line.split("|", 3)
        if os.path.isfile(p):
            rows.append(dict(path=p, text=text))
    return rows


def dur(path):
    import wave
    with wave.open(path, "rb") as w:
        return w.getnframes() / w.getframerate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:/WorkData/2026-10-19-03-29-21/out/久留美_音色验收")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sovits", default="", help="指定 SoVITS 权重（对照底模时用）")
    ap.add_argument("--gpt", default="", help="指定 GPT 权重（对照底模时用）")
    a = ap.parse_args()

    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    import soundfile as sf
    from GPT_SoVITS.inference_webui import change_gpt_weights, change_sovits_weights, get_tts_wav
    from tools.i18n.i18n import I18nAuto

    i18n = I18nAuto()
    sovits, gpt = pick_weights()
    if a.sovits:
        sovits = a.sovits
    if a.gpt:
        gpt = a.gpt
    print(f"[权重] SoVITS={os.path.basename(sovits)}  GPT={os.path.basename(gpt)}", flush=True)

    rows = load_rows()
    # 参考音频：4.5~7s（GPT-SoVITS 推荐 3~10s，取中间最稳）
    refs = [r for r in rows if 4.5 <= dur(r["path"]) <= 7.0]
    random.seed(a.seed)
    ref = random.choice(refs)
    print(f"[参考] {os.path.basename(ref['path'])} {dur(ref['path']):.2f}s | {ref['text']}", flush=True)

    pool = [r for r in rows if r["path"] != ref["path"]]
    random.shuffle(pool)
    targets = pool[: a.n]

    os.makedirs(a.out, exist_ok=True)
    change_gpt_weights(gpt_path=gpt)
    change_sovits_weights(sovits_path=sovits)

    items = []
    for i, r in enumerate(targets, 1):
        try:
            gen = list(get_tts_wav(
                ref_wav_path=ref["path"], prompt_text=ref["text"],
                prompt_language=i18n("日文"), text=r["text"],
                text_language=i18n("日文"), top_p=1, temperature=1,
            ))
            sr, audio = gen[-1]
            name = f"gen_{i:02d}.wav"
            sf.write(os.path.join(a.out, name), audio, sr)
            items.append(dict(no=i, text=r["text"], ref=r["path"], gen=name, ok=True))
            print(f"  {i:2d}/{len(targets)} {len(audio)/sr:5.2f}s  {r['text'][:28]}", flush=True)
        except Exception as e:
            items.append(dict(no=i, text=r["text"], ref=r["path"], gen="", ok=False))
            print(f"  {i:2d} 失败 {type(e).__name__}: {e}", flush=True)

    write_html(a.out, items, ref, sovits, gpt)
    ok = sum(1 for x in items if x["ok"])
    print(f"[完成] {ok}/{len(items)} 句 → {a.out}", flush=True)


def write_html(out, items, ref, sovits, gpt):
    def card(x):
        if not x["ok"]:
            return f'<div class="c"><div class="h">#{x["no"]} 合成失败</div><div class="t">{html.escape(x["text"])}</div></div>'
        rel_ref = os.path.relpath(x["ref"], out).replace(os.sep, "/")
        return f'''<div class="c">
  <div class="h">#{x["no"]} <span class="d">{x["text"]}</span></div>
  <div class="ab"><div><label>原声</label><audio controls preload="none" src="{rel_ref}"></audio></div>
  <div><label>合成</label><audio controls preload="none" src="{x["gen"]}"></audio></div></div>
</div>'''

    body = "\n".join(card(x) for x in items)
    rel_ref = os.path.relpath(ref["path"], out).replace(os.sep, "/")
    doc = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>久留美音色验收</title><style>
:root{{--bg:#0f1216;--card:#171c23;--line:#252c36;--tx:#e6ebf2;--dim:#8c99a8;--ac:#e0533d}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--tx);
font:14px/1.6 -apple-system,"Segoe UI","Yu Gothic UI",sans-serif;padding:28px 32px}}
h1{{font-size:19px;margin:0 0 6px}}.sub{{color:var(--dim);font-size:12px;margin-bottom:20px}}
.ref{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:22px}}
.ref b{{color:var(--ac)}}.c{{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:12px 16px;margin-bottom:10px}}.h{{font-size:13px;margin-bottom:8px}}
.d{{color:var(--dim);font-weight:400}}.ab{{display:flex;gap:26px;flex-wrap:wrap}}
.ab>div{{flex:1;min-width:220px}}label{{display:block;font-size:11px;color:var(--dim);margin-bottom:3px}}
audio{{width:100%;height:32px}}
</style></head><body>
<h1>久留美 · 音色验收（20 句）</h1>
<div class="sub">SoVITS {html.escape(os.path.basename(sovits))} · GPT {html.escape(os.path.basename(gpt))} ·
判据：不看文本盲听，能否认出是同一个角色</div>
<div class="ref"><b>参考音频（prompt）</b>：{html.escape(ref["text"])}
<div style="margin-top:8px"><audio controls preload="none" src="{rel_ref}"></audio></div></div>
{body}
</body></html>"""
    with open(os.path.join(out, "音色验收.html"), "w", encoding="utf-8") as f:
        f.write(doc)


if __name__ == "__main__":
    main()
