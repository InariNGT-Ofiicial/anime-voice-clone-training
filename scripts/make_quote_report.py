# -*- coding: utf-8 -*-
"""语录复刻对照页 —— 单句原样呈现版。

上一版的主体是「拼接合集」，是把每句剪首尾、补气口、拼起来、统一压峰值之后的产物，
已经听不出哪一句是谁的问题。这一版改掉：

  · 主体是 18 条单句（dingxie 5×2 + lidaxiao 4×2），模型输出什么就给什么
  · 不裁剪、不补静音、不拼接、不归一化；lines_raw 是 _parts 的逐字节复制
  · lines_eq 只做 4kHz 以上 −6dB 高频搁架，时间轴一个采样都不动
  · 每句都配 ASR 逐句回检：自由识别判成什么语言 + 强制语种转写与原文逐字比对
  · 拼接合集降级为附录折叠，只用于「整段连着听」的参考
"""
import difflib
import json
import os
import re

OUT = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语录复刻"

TITLE = {
    "dingxie": ("丁蟹", "《大时代》(1992)　郑少秋饰　法庭自辩 / 天台跳楼前", "hot　294Hz"),
    "lidaxiao": ("李大霄", "2016-09-13 微博「紧急视频」与水皮通话", "hot　294Hz"),
}
NOTE = {
    "dingxie": [
        "他的做人信条，全剧最出名的一句。",
        "杀了人却理直气壮 —— 丁蟹之所以被记住就在这。",
        "法庭结案陈词：「本案的重点不是我有沒有杀人，而是浪子回头金不换。」",
        "「技术性调整」是他在大奇迹日崩盘时的自我安慰，后来成了股市名言。",
        "天台对着四个儿子喊「十八年后又是一条好汉」，逼他们一起跳。",
    ],
    "lidaxiao": [
        "水皮问「国家队在哪」，他的回答。",
        "就是你说的那句：先救香港，再救内地。",
        "「先救香港起来之后，内地没问题，3000点能守住」——原话。",
        "视频最后一句。原话只有「听我的，没错」6 个字，两版模型都念不住（见坑表），扩成 10 字。",
    ],
}

# 底模 zero-shot 中文对照（cn_ab_test.py 实测，同一批句子、同一锚）
AB = [
    ("人善人欺天不欺，人恶人怕天不怕。", "人善其天不弃，人恶人怕天不怕", "讓善恨起見不及，讓惡人打見目吧"),
    ("这件事的重点不是我有没杀人，是浪子回头金不换。", "浪子回头惊不慌", "浪子回头，精不坏"),
    ("先救香港，再救内地，放心吧！", "先救香港在這內地，放心嗎", "先救香儿，再救内地，放心吧"),
    ("你们听我的，准没错！", "千万得捏死", "電話的，沒錯"),
]

PUNC = re.compile(r"[\s，。、！？·「」『』（）,\.!\?…—－─:：;；\"'“”‘’]")

# whisper 的中文输出常是繁体（別/技術/調整/這/內），直接和简体原文比字会把
# 同一个字判成错字。先折成简体再对齐，否则重合率全是假的。
try:
    from opencc import OpenCC
    _t2s = OpenCC("t2s")
except Exception:  # 没装就退化为不转换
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
    """漢数字 → 阿拉伯数字，只处理带「十/百/千」的串。
    「十八」/「18」、「三千」/「3000」本来同一个数，不归一会被算成错字。
    不含单位的（一绪 / 一条 / 一人）不动，避免把词拆坏。"""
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


def diff_html(ref, hyp):
    """把 hyp 按 ref 对齐后标出来：<del>多念的</del> / <ins>念错的</ins>"""
    if not hyp:
        return '<span class="miss">（未识别到内容）</span>'
    a, b = norm(ref), norm(hyp)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        seg = b[j1:j2]
        if op == "equal":
            out.append(seg)
        elif op == "insert":
            out.append(f"<ins>{seg}</ins>")
        elif op == "delete":
            out.append("<del>·</del>")
        else:  # replace
            out.append(f"<ins>{seg}</ins>")
    return "".join(out)


def acc(ref, hyp):
    if not hyp:
        return 0.0
    return difflib.SequenceMatcher(None, norm(ref), norm(hyp), autojunk=False).ratio()


CSS = """
:root{--bg:#0f1216;--card:#171c23;--line:#252c36;--tx:#e6ebf2;--dim:#8c99a8;--ac:#e0533d;
--ja:#8fa9c4;--ok:#4fa36b;--bad:#c9553f;--gold:#c9a24a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);
font:14px/1.75 -apple-system,"Segoe UI","Yu Gothic UI",sans-serif;padding:32px 36px;max-width:1080px}
h1{font-size:21px;margin:0 0 6px}
h2{font-size:15px;margin:28px 0 12px;color:var(--ac);border-left:3px solid var(--ac);padding-left:9px}
.sub{color:var(--dim);font-size:12.5px;margin-bottom:16px;line-height:1.85}
.c{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin-bottom:16px}
.hd{display:flex;align-items:baseline;gap:12px;margin-bottom:4px}
.hd b{font-size:16px;color:var(--ac)}
.sc{font-size:11.5px;color:var(--dim)}
.tone{font-size:11px;color:var(--gold);border:1px solid #4a3f22;border-radius:4px;padding:0 6px}
.lsec{margin-top:14px}
.lhd{font-size:12px;color:var(--dim);border-bottom:1px solid var(--line);padding-bottom:5px;
margin-bottom:10px;display:flex;justify-content:space-between;gap:10px}
.lhd b{color:var(--tx);font-weight:600;font-size:12.5px}
.L{border-left:2px solid var(--line);padding:0 0 0 13px;margin-bottom:16px}
.L:last-child{margin-bottom:4px}
.L .top{display:flex;gap:10px;align-items:baseline;margin-bottom:3px}
.L .n{color:var(--ac);font-size:11px;font-weight:600;min-width:16px;font-family:monospace}
.L .tx{font-size:13.5px}
.L .tx2{font-size:11.5px;color:var(--ja);margin:1px 0 6px 26px}
audio{width:100%;height:30px;margin:0 0 4px}
.lb2{font-size:10.5px;color:var(--dim);margin-bottom:1px}
.mt{font-size:11px;color:var(--dim);font-family:monospace;margin:2px 0 5px 0;line-height:1.7}
.mt s{color:#7a6a66;text-decoration:none}
.mt em{color:var(--ok);font-style:normal}
.asr{background:#131820;border:1px solid var(--line);border-radius:7px;padding:7px 11px;font-size:11.5px;line-height:1.75}
.asr .k{color:var(--dim);font-size:10.5px;letter-spacing:.02em}
.asr .v{font-family:"Yu Gothic UI",monospace}
.asr ins{background:rgba(224,83,61,.20);color:#f0937f;text-decoration:none;border-bottom:1px solid #b8472f}
.asr del{color:#6b5a56;text-decoration:none}
.asr .miss{color:var(--bad)}
.asr .rt{float:right;font-family:monospace;font-size:11px}
.rt.g{color:var(--ok)}.rt.m{color:var(--gold)}.rt.b{color:var(--bad)}
.note{font-size:11.5px;color:var(--dim);margin:4px 0 0 26px}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin:6px 0 12px}
th,td{text-align:left;padding:6px 9px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--dim);font-weight:500;font-size:11px}
td.q{width:40%}td.m{width:30%}td.b{width:30%;color:#8f7f7a}
.warn{background:#1f1613;border:1px solid #4a2a24;border-radius:9px;padding:13px 17px;
font-size:12.5px;line-height:1.85;margin-bottom:18px;color:#d9c4bd}.warn b{color:var(--ac)}
.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px;
font-size:13px;line-height:1.9}
code{background:#0b0e12;padding:1px 5px;border-radius:3px;color:#cfd8e3;font-size:12px}
details{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 18px;margin-bottom:14px}
details summary{cursor:pointer;font-size:13px;color:var(--dim)}
details[open] summary{margin-bottom:10px;color:var(--tx)}
details .au{margin:10px 0}
details .au .lb2{font-size:11.5px;color:var(--dim);margin-bottom:3px}
tr.ref td{background:rgba(79,163,107,.10);color:var(--ok)}
"""


def main():
    L = json.load(open(os.path.join(OUT, "lines_single.json"), encoding="utf-8"))
    A = {r["key"]: r for r in json.load(open(os.path.join(OUT, "lines_asr.json"), encoding="utf-8"))}
    Q = json.load(open(os.path.join(OUT, "quotes.json"), encoding="utf-8"))
    m2 = {}
    for m in Q:
        m2.setdefault(m["id"], {})[m["lang"]] = m

    by = {}
    for r in L:
        by.setdefault(r["qid"], {}).setdefault(r["lang"], []).append(r)
    for q in by.values():
        for k in q:
            q[k].sort(key=lambda r: r["idx"])

    LAB = {"zh": "中文原文（跨语种硬念）", "ja": "日语意译（模型能力内）"}
    blocks = []
    for qid, langs in by.items():
        who, src, tone = TITLE.get(qid, (qid, "", ""))
        secs = []
        for lk in ("zh", "ja"):
            rows = langs.get(lk)
            if not rows:
                continue
            other = "ja" if lk == "zh" else "zh"
            otxt = m2[qid][other]
            okey = "lines_ja" if other == "ja" else "lines_zh"

            # 汇总
            tot = sum(r["dur"] for r in rows)
            ap0 = sum(r["b0"][0] for r in rows) / len(rows)
            ap1 = sum(r["b1"][0] for r in rows) / len(rows)
            h0 = sum(r["b0"][1] for r in rows) / len(rows)
            h1 = sum(r["b1"][1] for r in rows) / len(rows)

            items = []
            for r in rows:
                a = A.get(r["key"], {})
                ref = r["text"]
                hyp = a.get("forced", "")
                ratio = acc(ref, hyp)
                cls = "g" if ratio >= 0.90 else ("m" if ratio >= 0.70 else "b")
                det = f'{a.get("det","?")} {a.get("det_p",0):.2f}'
                top = " / ".join(f"{k} {v:.2f}" for k, v in a.get("top", []))
                seed = f'seed {r["seed"]}' if r["seed"] else "seed 未记录"
                rate = f'{r["cps"]:.1f}字/s' if r["cps"] else "—"
                d = diff_html(ref, hyp)
                cps_bad = r["cps"] and not (3.0 <= r["cps"] <= 6.8)
                items.append(f'''<div class="L">
<div class="top"><span class="n">{r["idx"]:02d}</span><span class="tx">{ref}</span></div>
<div class="tx2">↳ {otxt[okey][r["idx"]-1]}</div>
<div class="lb2">模型原样输出（未裁剪 · 未拼接 · 未归一化）</div>
<audio controls preload="none" src="lines_raw/{r["key"]}.wav"></audio>
<div class="lb2">同上，仅 4kHz 以上 −6dB 搁架去气声（时间轴不动）</div>
<audio controls preload="none" src="lines_eq/{r["key"]}.wav"></audio>
<div class="mt">{r["dur"]:.2f}s / 有效 {r["core"]:.2f}s · 峰值 {r["peak"]:.2f} · {seed} ·
{rate}{" ⚠超出 3.0–6.8" if cps_bad else ""} ·
非周期度 <s>{r["b0"][0]:.3f}</s>→<em>{r["b1"][0]:.3f}</em> ·
4-8k <s>{r["b0"][1]:.1f}%</s>→<em>{r["b1"][1]:.1f}%</em></div>
<div class="asr"><span class="rt {cls}">字面重合 {ratio*100:.0f}%</span>
<span class="k">ASR 自由判定</span> <span class="v">{det}</span>（{top}）<br>
<span class="k">强制 {lk} 转写</span> <span class="v">{d}</span></div>
<div class="note">{NOTE.get(qid, [""] * 9)[r["idx"]-1] if r["idx"]-1 < len(NOTE.get(qid, [])) else ""}</div>
</div>''')

            secs.append(f'''<div class="lsec"><div class="lhd"><span><b>{LAB[lk]}</b>　{len(rows)} 句</span>
<span>合计 {tot:.1f}s · 非周期度均值 {ap0:.3f}→{ap1:.3f} · 4-8k 均值 {h0:.1f}%→{h1:.1f}%</span></div>
{"".join(items)}</div>''')

        blocks.append(f'''<div class="c"><div class="hd"><b>{who}</b><span class="sc">{src}</span>
<span class="tone">{tone}</span></div>{"".join(secs)}</div>''')

    # 气声总表
    brow = []
    for qid in by:
        for lk in ("zh", "ja"):
            for r in by[qid].get(lk, []):
                brow.append((f'{TITLE[qid][0]}·{"中" if lk=="zh" else "日"}{r["idx"]:02d}', r))
    btab = "".join(
        f'<tr><td>{n}</td><td class="m">{r["b0"][0]:.3f}</td><td class="m">{r["b0"][1]:.1f}%</td>'
        f'<td class="m">{r["b0"][2]:.2f}</td><td class="b">{r["b1"][0]:.3f}</td>'
        f'<td class="b">{r["b1"][1]:.1f}%</td><td class="b">{r["b1"][2]:.2f}</td></tr>'
        for n, r in brow)

    ab = "".join(f'<tr><td class="q">{q}</td><td class="m">{a}</td><td class="b">{b}</td></tr>'
                 for q, a, b in AB)

    # 附录：拼接合集（降级，仅作连听参考）
    olds = []
    for qid, langs in m2.items():
        for lk in ("zh", "ja"):
            m = langs.get(lk)
            if not m:
                continue
            fn, pf = m["file"], m["file"].replace(".wav", "_polish.wav")
            aud = f'<audio controls preload="none" src="{pf}"></audio>' if os.path.exists(os.path.join(OUT, pf)) else ""
            aud2 = f'<audio controls preload="none" src="{fn}"></audio>'
            olds.append(f'''<div class="au"><div class="lb2">{TITLE[qid][0]}·{"中文" if lk=="zh" else "日语"}
{m["dur"]}s</div>{aud}{aud2}</div>''')

    doc = f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>久留美 · 语录复刻（单句原样呈现）</title><style>{CSS}</style></head><body>
<h1>久留美 · 语录复刻　<span style="font-size:13px;color:#8c99a8;font-weight:400">单句原样呈现</span></h1>
<div class="sub">音色 <code>kurumi_v2_e8_s224</code> + <code>kurumi_v2-e15</code>，语气档 hot（294Hz 激动陈情）。<br>
<b>这一版不做任何时间轴处理</b>：18 条单句逐条独立播放，模型输出什么就是什么。
<code>lines_raw</code> 是合成结果的逐字节复制 —— 没剪首尾、没补静音、没拼接、没统一压峰值。
<code>lines_eq</code> 只在频域对 4kHz 以上做 −6dB 搁架，一个采样都没挪。</div>

<div class="warn"><b>为什么改成单句：</b>上一版把每句剪到「首 20ms / 尾 60ms」再加 0.32s 气口拼成一整段，
合成器自带的句首渐入（58–290ms）和句尾衰减（300ms）全被削掉 —— 这就是你听到的「气口和尾声被切」。
而且拼接 + 统一压峰值之后，某一句念崩了也听不出是哪一句的问题。<br>
现在每条都能单独听、单独核：<b>ASR 逐句回检</b>给出「模型实际念出来的字」与原文逐字比对，错在哪一个字一目了然。</div>

<div class="warn"><b>核心限制：模型只学过日语。</b>157 条训练数据 / 8 分 12 秒，全部日语干声，它没有中文发音能力。
中文那 9 条是拿日语口音硬念 —— 声纹没崩（余弦 0.73，真人上限 0.77），但<b>同音字会错、「金不换」这种生僻搭配整个糊掉</b>。
每句下面的「字面重合 %」就是这个硬伤的直接量化。要真正的中文久留美只能补中文干声重训。</div>

<h2>一、18 条单句</h2>
<div class="sub" style="margin:2px 0 12px">每条语录下先中文后日语。<b>原文</b>用亮色，下方 ↳ 是另一语种的对照。
音频第一轨是<b>模型原样输出</b>，第二轨是只做过高频搁架的同一条。ASR 里 <ins>橙色</ins> 是念错的字，
<del>·</del> 表示整字丢失（比对前已去标点、把繁体折成简体、把「十八/三千」折成数字，
只为不虚报错字）。<br>
丁蟹那 9 条标注「seed 未记录」——生成时脚本覆盖写同一个 json，把前一批记录冲掉了（已修），
不影响这次播放，但想逐字复现某一句得先重跑。</div>
{"".join(blocks)}

<h2>二、气声：逐句前后对比</h2>
<div class="sub" style="margin:2px 0 10px">非周期度越高越「气」，4-8kHz 占比是高频嘶声的直接量，
频谱斜率越平越气。真人干声基准：非周期度 0.584–0.632、4-8k 0.2–0.3%、斜率 −6.3 ~ −7.7。</div>
<table>
<tr><th rowspan="2">单句</th><th colspan="3" style="text-align:center;border-bottom:1px solid var(--line)">原样输出</th>
<th colspan="3" style="text-align:center;border-bottom:1px solid var(--line)">−6dB 搁架后</th></tr>
<tr><th>非周期度</th><th>4-8k 占比</th><th>频谱斜率</th><th>非周期度</th><th>4-8k 占比</th><th>频谱斜率</th></tr>
{btab}
<tr class="ref"><td>真人干声（基准）</td><td class="m">0.584–0.632</td><td class="m">0.2–0.3%</td><td class="m">−6.3 ~ −7.7</td>
<td colspan="3" style="color:#6f7c8b">合成音频的高频嘶声原本是真人干声的 5–10 倍，这就是「气声重」的来源</td></tr>
</table>

<div class="box">
<b>修法取舍（为什么只动了 EQ）：</b><br>
· <b>WORLD 压低非周期度</b>（ap×0.78，按帧能量加权、只压浊音帧）：非周期度能降到 <b>0.57–0.59</b>，正中真人区间。
但它要把整段拆成 F0 / 包络 / 非周期度再合成，<b>会咬字</b> ——「好汉」变「河」、「天不怕」变「天不安」。
注意 k=0.90 和 k=0.78 错得一模一样，说明是<b>重合成本身</b>的问题，不是压太狠，调参无效。<br>
· <b>高频搁架 EQ</b>（1kHz 以下不动，1–4k −2dB，4k 以上 −6dB）：<b>不重合成，一个字都不会丢</b>。
4-8k 从 1.6% 降到 <b>0.8%</b>、斜率 −5.50 → <b>−6.51</b>（都进真人区间），代价是非周期度只降到 0.679，没到真人水平。<br>
<b>选了 EQ</b>：复刻语录念错字是硬伤，闷一点可以接受；实测 −8dB 开始丢字，−6dB 是拐点。<br><br>
<b>所以「气声重」只解决了一半</b>：高频嘶声压到真人区间，但谐波结构散（非周期度 0.65–0.70）是 8 分钟数据学不到足够细节的结果，
后处理压不下去 —— 除非接受咬字损伤。这一条如实留着。
</div>

<h2>三、中文到底行不行：微调模型 vs 原版底模</h2>
<div class="sub" style="margin:2px 0 10px">
一度以为「底模中文更强」——底模 s2G2333k 是中英日训练的，音色靠参考音频传（此前验收底模 zero-shot 声纹 0.678，比微调 0.655 还高）。
用同一批句子实测后<b>假设被否掉一半</b>：现代白话底模确实顺，文言/成语式直接崩成假名乱码。</div>
<table><tr><th>句子</th><th>微调模型（本页交付版）</th><th>原版底模 zero-shot</th></tr>{ab}</table>
<div class="sub" style="margin:2px 0 0">两张都是用 <code>--force zh</code> 强制中文识别的结果，避免 ASR 因短音频误判语种。
结论：<b>文言句用微调、白话句两者都能用</b>，但底模在句长稍长时会整体崩，不适合当主力。</div>

<h2>四、结论</h2>
<div class="box">
<b>能交付的：</b>日语版两条（9 句），字面覆盖 90%+，音色在原生区间。<br>
<b>能听但有瑕疵的：</b>中文版两条（9 句）。李大霄前 3 句几乎逐字正确（「先救香港，再救内地，放心吧」完整），
只有末句「准没错」塌了；丁蟹 5 句全念出，但「欺 / 金不换 / 没做错」几处错字，逐句标注见上。<br>
<b>做不到的：</b>真正的中文发音。训练语料全是日语，这是数据层面的天花板，不是参数能调的。<br><br>
<b>两条已如实留着的问题：</b>① 非周期度压不到真人区间（0.65–0.70 vs 0.58–0.63）；
② 8 条被误剔的尖叫素材（约 15.5s 高音区）还没补训回模型。
</div>

<h2>附录：拼接合集（已降级，仅作连听参考）</h2>
<details><summary>展开 —— 4 条拼接版（剪首尾 + 补 0.32s 气口 + 统一压峰值，<b>不是</b>交付物）</summary>
<div class="sub" style="margin:0 0 8px">每组两条：上为精修版、下为原版。
这个版本<b>动过时间轴</b>，句首渐入和句尾衰减被削掉，只用来快速判断整体节奏，不作为逐句判断依据。</div>
{"".join(olds)}
</details>
</body></html>'''
    p = os.path.join(OUT, "语录复刻.html")
    open(p, "w", encoding="utf-8").write(doc)
    print("→", p)
    print(f"单句 {len(L)} 条 / ASR {len(A)} 条 / 语录 {len(m2)} 组")


if __name__ == "__main__":
    main()
