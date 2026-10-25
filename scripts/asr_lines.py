# -*- coding: utf-8 -*-
"""逐句 ASR 回检：模型到底念出了什么字。

之前的 ASR 是拿拼接后的整段跑一次，只能报「整条语录错了几处」。
用户要的是单句原样呈现，那就得逐句给证据：这句话模型说出来是什么。

两遍：
  1) 自由识别（不指定语言）—— 记录它自己判成什么语言、置信度多少。
     中文句子如果被判成日语，那就是「拿日语口音硬念」的直接证据。
  2) 强制语言（zh 句 force zh / ja 句 force ja）—— 拿这遍的转写去和原文比字，
     避免自由识别因短音频误判语种而整句变成假名。
"""
import glob
import json
import os
import sys

ANIME = r"D:/WorkData/2026-10-19-03-29-21/anime-lines"
sys.path.insert(0, ANIME)
from anime_lines import Transcriber, find_whisper_model  # noqa: E402

OUT = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语录复刻"
RAW = os.path.join(OUT, "lines_raw")


def one(tr, p, lang):
    segs, info = tr.transcribe(p, language=lang)
    txt = "".join(s["text"] for s in segs).strip()
    return txt, info


def main():
    tr = Transcriber(find_whisper_model(None), device="cuda")
    rows = []
    for p in sorted(glob.glob(os.path.join(RAW, "*.wav"))):
        key = os.path.basename(p)[:-4]
        qid, lang, idx = key.split("_")
        free, fi = one(tr, p, None)
        top = sorted(fi.all_language_probs, key=lambda x: -x[1])[:2]
        forced, _ = one(tr, p, "zh" if lang == "zh" else "ja")
        rows.append(dict(key=key, qid=qid, lang=lang, idx=int(idx),
                         free=free, det=fi.language, det_p=round(float(fi.language_probability), 2),
                         top=[[k, round(float(v), 2)] for k, v in top],
                         forced=forced))
        print(f"{key:16s} [{fi.language} {fi.language_probability:.2f}] {free}", flush=True)
        print(f"{'':16s} forced[{lang}] {forced}", flush=True)
    json.dump(rows, open(os.path.join(OUT, "lines_asr.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n{len(rows)} 条 → lines_asr.json")


if __name__ == "__main__":
    main()
