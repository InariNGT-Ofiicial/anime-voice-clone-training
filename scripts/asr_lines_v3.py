# -*- coding: utf-8 -*-
"""逐句 ASR 回检（v3）：模型到底念出了什么字、句尾那几个字有没有念完。

每句两遍：
  1) 自由识别 —— 记录它自己判成什么语言、置信度（短音频判断不可靠，仅作参考）
  2) 强制语种 —— 与原文逐字比对，给出字面重合率；并单独看**最后三个字**在不在转写里

「末三字念出率」是这次重训的直接考核项：v2 的语录尾音丢失（「人善人欺天不欺」的
「不欺」、「准没错」整句塌掉）在字面重合上会被长句稀释，只有单独量句尾才看得见。
"""
import glob
import json
import os
import re
import sys

ANIME = r"D:/WorkData/2026-10-19-03-29-21/anime-lines"
sys.path.insert(0, ANIME)
from anime_lines import Transcriber, find_whisper_model  # noqa: E402

OUT = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语录复刻"

PUNC = re.compile(r"[\s，。、！？·「」『』（）,\.!\?…—－─:：;；\"'“”‘’]")
try:
    from opencc import OpenCC
    _t2s = OpenCC("t2s")
except Exception:
    _t2s = None

_CN = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CNU = {"十": 10, "百": 100, "千": 1000}


def _cn2int(s):
    total = cur = 0
    for ch in s:
        if ch in _CN:
            cur = _CN[ch]
        elif ch in _CNU:
            total += (cur or 1) * _CNU[ch]
            cur = 0
        else:
            return None
    return total + cur


def numify(s):
    def rep(m):
        t = m.group(0)
        if not any(u in t for u in _CNU):
            return t
        v = _cn2int(t)
        return str(v) if v is not None else t
    return re.sub(r"[零〇一二三四五六七八九十百千]+", rep, s)


def norm(s):
    if _t2s is not None:
        s = _t2s.convert(s)
    return numify(PUNC.sub("", s))


def main():
    txt = {}
    for m in json.load(open(os.path.join(OUT, "quotes.json"), encoding="utf-8")):
        for i, ln in enumerate(m["lines_zh"], 1):
            txt[(m["id"], "zh", i)] = ln
        for i, ln in enumerate(m["lines_ja"], 1):
            txt[(m["id"], "ja", i)] = ln

    tr = Transcriber(find_whisper_model(None), device="cuda")
    out = {}
    for raw in ("lines_raw_v3", "_v2_lines_raw"):
        rows = []
        for p in sorted(glob.glob(os.path.join(OUT, raw, "*.wav"))):
            key = os.path.basename(p)[:-4]
            qid, lang, idx = key.split("_")
            ref = txt[(qid, lang, int(idx))]
            segs, fi = tr.transcribe(p, language=None)
            free = "".join(s["text"] for s in segs).strip()
            top = sorted(fi.all_language_probs, key=lambda x: -x[1])[:2]
            segs2, _ = tr.transcribe(p, language="zh" if lang == "zh" else "ja")
            forced = "".join(s["text"] for s in segs2).strip()
            a, b = norm(ref), norm(forced)
            import difflib
            ratio = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if b else 0.0
            rows.append(dict(key=key, qid=qid, lang=lang, idx=int(idx), ref=ref,
                             free=free, det=fi.language,
                             det_p=round(float(fi.language_probability), 2),
                             top=[[k, round(float(v), 2)] for k, v in top],
                             forced=forced, ratio=round(ratio, 3),
                             tail3=bool(a) and a[-3:] in b,
                             tail2=bool(a) and a[-2:] in b))
            print(f"{raw[:12]:12s} {key:18s} 重合{ratio*100:3.0f}% 末三字{'✓' if rows[-1]['tail3'] else '✗'} "
                  f"[{fi.language} {fi.language_probability:.2f}] {forced[:30]}", flush=True)
        out[raw] = rows

    json.dump(out["lines_raw_v3"], open(os.path.join(OUT, "lines_asr_v3.json"), "w",
                                        encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(out["_v2_lines_raw"], open(os.path.join(OUT, "_v2_lines_asr.json"), "w",
                                        encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n=== 汇总 ===")
    for raw, rows in out.items():
        if not rows:
            continue
        for lk in ("ja", "zh"):
            rs = [r for r in rows if r["lang"] == lk]
            if not rs:
                continue
            r3 = sum(r["tail3"] for r in rs) / len(rs) * 100
            rt = sum(r["ratio"] for r in rs) / len(rs) * 100
            print(f"{raw[:12]:12s} {lk}  {len(rs)} 句  末三字念出 {r3:3.0f}%  平均字重合 {rt:3.0f}%")
    print("\n失败明细（末三字丢失）：")
    for raw, rows in out.items():
        for r in rows:
            if not r["tail3"]:
                print(f"  {raw[:12]:12s} {r['key']:18s} 应念…{r['ref'][-6:]}  实得…{r['forced'][-8:]}")


if __name__ == "__main__":
    main()
