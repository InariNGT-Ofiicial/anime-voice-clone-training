# -*- coding: utf-8 -*-
"""v3 语录报告：单句原样呈现 + v2/v3 逐句对照。

主体仍是 18 条单句（模型输出什么给什么），新增：
  · 每句一条 v2 / v3 并排对照（同一锚、同一 seed 序列、同一 EQ 链，只有权重不同）
  · 句尾三项硬指标：末三字念出与否、尾 10% 相对句内 90 分位电平、5ms 包络衰减时长
  · 汇总：日语 9 句末三字 56%→100%、中文 9 句 33%→78%
"""
import difflib
import json
import os
import re

OUT = r"D:/WorkData/2026-10-19-03-29-21/out/久留美_语录复刻"

TITLE = {
    "dingxie": ("丁蟹", "《大时代》(1992)　郑少秋饰　法庭自辩 / 天台跳楼前"),
    "lidaxiao": ("李大霄", "2016-09-13 微博「紧急视频」与水皮通话"),
}
NOTE = {
    "dingxie": [
        "他的做人信条，全剧最出名的一句。",
        "杀了人却理直气壮 —— 丁蟹之所以被记住就在这。",
        "法庭结案陈词。v2 把「金不换」念成「惊不慌」，v3 修回来了。",
        "「技术性调整」是他在大奇迹日崩盘时的自我安慰。v2 整句只剩「别怕，是技术性调整」，"
        "后面那个「别怕」被吞掉；v3 念全了。",
        "天台对着四个儿子喊的一句。",
    ],
    "lidaxiao": [
        "水皮问「国家队在哪」，他的回答。",
        "就是你说的那句：先救香港，再救内地。v3 这版念糊了（ASR 判成日语「仙女相干，再说那一句」），"
        "v2 的「放心嗎」是收尾不全，两句都不算好 —— 如实标出。",
        "「先救香港起来之后，内地没问题，3000 点能守住」—— 原话。",
        "视频最后一句。v3 把「准没错」念成「这没错」，比 v2 的「准备走」近了一步但还没对。",
    ],
}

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


def diff_html(ref, hyp):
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
        else:
            out.append(f"<ins>{seg}</ins>")
    return "".join(out)


CSS = """
:root{--bg:#0f1216;--card:#171c23;--line:#252c36;--tx:#e6ebf2;--dim:#8c99a8;--ac:#e0533d;
--ja:#8fa9c4;--ok:#4fa36b;--bad:#c9553f;--gold:#c9a24a;--v2:#6b7684}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);
font:14px/1.75 -apple-system,"Segoe UI","Yu Gothic UI",sans-serif;padding:32px 36px;max-width:1100px}
h1{font-size:21px;margin:0 0 6px}
h2{font-size:15px;margin:30px 0 12px;color:var(--ac);border-left:3px solid var(--ac);padding-left:9px}
.sub{color:var(--dim);font-size:12.5px;margin-bottom:16px;line-height:1.85}
.c{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin-bottom:18px}
.hd{display:flex;align-items:baseline;gap:12px;margin-bottom:4px}
.hd b{font-size:16px;color:var(--ac)}
.sc{font-size:11.5px;color:var(--dim)}
.lsec{margin-top:14px}
.lhd{font-size:12px;color:var(--dim);border-bottom:1px solid var(--line);padding-bottom:5px;
margin-bottom:10px;display:flex;justify-content:space-between;gap:10px}
.lhd b{color:var(--tx);font-weight:600;font-size:12.5px}
.L{border-left:2px solid var(--line);padding:0 0 0 13px;margin-bottom:18px}
.L:last-child{margin-bottom:4px}
.L .top{display:flex;gap:10px;align-items:baseline;margin-bottom:3px}
.L .n{color:var(--ac);font-size:11px;font-weight:600;min-width:16px;font-family:monospace}
.L .tx{font-size:13.5px}
.L .tx2{font-size:11.5px;color:var(--ja);margin:1px 0 7px 26px}
audio{width:100%;height:30px;margin:0 0 3px}
.lb2{font-size:10.5px;color:var(--dim);margin-bottom:1px}
.lb2 .tag{display:inline-block;border-radius:3px;padding:0 5px;margin-right:5px;font-size:10px}
.tag.v3{background:#1d3326;color:var(--ok);border:1px solid #2c4c37}
.tag.v2{background:#22262d;color:var(--v2);border:1px solid #333a44}
.mt{font-size:11px;color:var(--dim);font-family:monospace;margin:3px 0 5px 0;line-height:1.7}
.mt s{color:#7a6a66;text-decoration:none}
.mt em{color:var(--ok);font-style:normal}
.asr{background:#131820;border:1px solid var(--line);border-radius:7px;padding:7px 11px;font-size:11.5px;line-height:1.75;margin-bottom:5px}
.asr .k{color:var(--dim);font-size:10.5px}
.asr .v{font-family:"Yu Gothic UI",monospace}
.asr ins{background:rgba(224,83,61,.20);color:#f0937f;text-decoration:none;border-bottom:1px solid #b8472f}
.asr del{color:#6b5a56;text-decoration:none}
.asr .rt{float:right;font-family:monospace;font-size:11px}
.rt.g{color:var(--ok)}.rt.m{color:var(--gold)}.rt.b{color:var(--bad)}
.t3{font-family:monospace;font-size:10.5px;border-radius:3px;padding:0 5px}
.t3.ok{background:#1d3326;color:var(--ok)}.t3.no{background:#331d1d;color:#e0907f}
.note{font-size:11.5px;color:var(--dim);margin:4px 0 0 26px}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin:6px 0 12px}
th,td{text-align:left;padding:6px 9px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--dim);font-weight:500;font-size:11px}
td.n{font-family:monospace;color:var(--dim);font-size:11px}
.warn{background:#1f1613;border:1px solid #4a2a24;border-radius:9px;padding:13px 17px;
font-size:12.5px;line-height:1.85;margin-bottom:18px;color:#d9c4bd}.warn b{color:var(--ac)}
.ok{background:#131f18;border:1px solid #24403a;border-radius:9px;padding:13px 17px;
font-size:12.5px;line-height:1.85;margin-bottom:18px;color:#c3d9cb}.ok b{color:var(--ok)}
.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px;
font-size:13px;line-height:1.9}
code{background:#0b0e12;padding:1px 5px;border-radius:3px;color:#cfd8e3;font-size:12px}
.big{display:flex;gap:14px;margin:6px 0 16px}
.kpi{flex:1;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px}
.kpi .t{font-size:11px;color:var(--dim);margin-bottom:4px}
.kpi .v{font-size:20px;font-family:monospace;color:var(--tx)}
.kpi .v i{font-style:normal;font-size:12px;color:var(--dim)}
.kpi .d{font-size:11.5px;color:var(--ok);font-family:monospace;margin-top:2px}
"""


def main():
    L = json.load(open(os.path.join(OUT, "lines_single_v3.json"), encoding="utf-8"))
    L2 = {r["key"]: r for r in json.load(open(os.path.join(OUT, "_v2_lines_single.json"),
                                              encoding="utf-8"))}
    A = {r["key"]: r for r in json.load(open(os.path.join(OUT, "lines_asr_v3.json"),
                                             encoding="utf-8"))}
    A2 = {r["key"]: r for r in json.load(open(os.path.join(OUT, "_v2_lines_asr.json"),
                                              encoding="utf-8"))}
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

    def stat(rows, asr):
        ja = [r for r in rows if r["lang"] == "ja"]
        zh = [r for r in rows if r["lang"] == "zh"]
        f = lambda rs, fn: (sum(fn(r) for r in rs) / len(rs)) if rs else 0.0
        return dict(
            ja_t3=f(ja, lambda r: asr[r["key"]]["tail3"]) * 100,
            zh_t3=f(zh, lambda r: asr[r["key"]]["tail3"]) * 100,
            ja_ra=f(ja, lambda r: asr[r["key"]]["ratio"]) * 100,
            zh_ra=f(zh, lambda r: asr[r["key"]]["ratio"]) * 100,
            tail=f([r for r in rows if r["tail_db"] > -100], lambda r: r["tail_db"]),
            fall=f(rows, lambda r: r["tail_fall"]) * 1000,
            n=len(rows))

    s3 = stat(L, A)
    s2 = stat(list(L2.values()), A2)

    LAB = {"zh": "中文原文（跨语种硬念）", "ja": "日语意译（模型能力内）"}
    blocks = []
    for qid, langs in by.items():
        who, src = TITLE[qid]
        secs = []
        for lk in ("zh", "ja"):
            rows = langs.get(lk)
            if not rows:
                continue
            other = "ja" if lk == "zh" else "zh"
            okey = "lines_ja" if other == "ja" else "lines_zh"
            otxt = m2[qid][other]

            items = []
            for r in rows:
                a, a2 = A.get(r["key"], {}), A2.get(r["key"], {})
                o = L2.get(r["key"], {})
                ref = r["text"]
                ratio = a.get("ratio", 0)
                cls = "g" if ratio >= 0.90 else ("m" if ratio >= 0.70 else "b")
                det = f'{a.get("det","?")} {a.get("det_p",0):.2f}'
                rate = f'{r["cps"]:.1f}字/s' if r["cps"] else "—"
                seed = f'seed {r["seed"]}' if r["seed"] is not None else "seed 未记录"
                td = f'{r["tail_db"]:.1f}dB' if r["tail_db"] > -100 else '已归零'
                td2 = f'{o.get("tail_db",0):.1f}dB' if o.get("tail_db", 0) > -100 else '已归零'
                n_ = NOTE.get(qid, [""] * 9)
                items.append(f'''<div class="L">
<div class="top"><span class="n">{r["idx"]:02d}</span><span class="tx">{ref}</span></div>
<div class="tx2">↳ {otxt[okey][r["idx"]-1]}</div>
<div class="lb2"><span class="tag v3">v3</span>模型原样输出（未裁剪 · 未拼接 · 未归一化）</div>
<audio controls preload="none" src="lines_raw_v3/{r["key"]}.wav"></audio>
<div class="mt">{r["dur"]:.2f}s / 有效 {r["core"]:.2f}s · 峰值 {r["peak"]:.2f} · {seed} · {rate} ·
尾10% <em>{td}</em> · 衰减 {r["tail_fall"]*1000:.0f}ms</div>
<div class="asr"><span class="rt {cls}">字重合 {ratio*100:.0f}%</span>
<span class="t3 {"ok" if a.get("tail3") else "no"}">末三字 {"✓ 念出" if a.get("tail3") else "✗ 丢失"}</span>
&nbsp;<span class="k">ASR 判定</span> <span class="v">{det}</span><br>
<span class="k">强制 {lk} 转写</span> <span class="v">{diff_html(ref, a.get("forced",""))}</span></div>

<div class="lb2"><span class="tag v2">v2</span>同一句、同一锚、同一 seed 序列，仅权重不同</div>
<audio controls preload="none" src="_v2_lines_raw/{r["key"]}.wav"></audio>
<div class="mt">{o.get("dur",0):.2f}s · 峰值 {o.get("peak",0):.2f} ·
尾10% <s>{td2}</s> · 衰减 {o.get("tail_fall",0)*1000:.0f}ms</div>
<div class="asr"><span class="rt {("g" if a2.get("ratio",0)>=0.9 else ("m" if a2.get("ratio",0)>=0.7 else "b"))}">字重合 {a2.get("ratio",0)*100:.0f}%</span>
<span class="t3 {"ok" if a2.get("tail3") else "no"}">末三字 {"✓" if a2.get("tail3") else "✗ 丢失"}</span>
&nbsp;<span class="k">强制 {lk} 转写</span> <span class="v">{diff_html(ref, a2.get("forced",""))}</span></div>
<div class="lb2" style="margin-top:6px">v3 + 4kHz 以上 −6dB 搁架去气声（时间轴不动）</div>
<audio controls preload="none" src="lines_eq_v3/{r["key"]}.wav"></audio>
<div class="note">{n_[r["idx"]-1] if r["idx"]-1 < len(n_) else ""}</div>
</div>''')

            tot = sum(r["dur"] for r in rows)
            ap0 = sum(r["b0"][0] for r in rows) / len(rows)
            ap1 = sum(r["b1"][0] for r in rows) / len(rows)
            h0 = sum(r["b0"][1] for r in rows) / len(rows)
            h1 = sum(r["b1"][1] for r in rows) / len(rows)
            secs.append(f'''<div class="lsec"><div class="lhd"><span><b>{LAB[lk]}</b>　{len(rows)} 句</span>
<span>合计 {tot:.1f}s · 非周期度 {ap0:.3f}→{ap1:.3f} · 4-8k {h0:.1f}%→{h1:.1f}%</span></div>
{"".join(items)}</div>''')

        blocks.append(f'''<div class="c"><div class="hd"><b>{who}</b><span class="sc">{src}</span></div>
{"".join(secs)}</div>''')

    # 逐句对照表
    trow = []
    for r in L:
        o, a, a2 = L2.get(r["key"], {}), A.get(r["key"], {}), A2.get(r["key"], {})
        d = r["dur"] - o.get("dur", 0)
        trow.append(
            f'<tr><td class="n">{r["qid"]}·{r["lang"]}{r["idx"]:02d}</td>'
            f'<td>{r["text"][:26]}</td>'
            f'<td>{o.get("dur",0):.2f}s</td><td>{r["dur"]:.2f}s</td>'
            f'<td class="n">{d:+.2f}s</td>'
            f'<td>{"✓" if a2.get("tail3") else "✗"}</td><td>{"✓" if a.get("tail3") else "✗"}</td>'
            f'<td class="n">{a2.get("ratio",0)*100:.0f}% → {a.get("ratio",0)*100:.0f}%</td></tr>')

    kpi = f'''<div class="big">
<div class="kpi"><div class="t">日语 9 句 · 末三字念出率</div>
<div class="v">{s2["ja_t3"]:.0f}% → {s3["ja_t3"]:.0f}%<i></i></div>
<div class="d">+{s3["ja_t3"]-s2["ja_t3"]:.0f} 个百分点</div></div>
<div class="kpi"><div class="t">中文 9 句 · 末三字念出率</div>
<div class="v">{s2["zh_t3"]:.0f}% → {s3["zh_t3"]:.0f}%<i></i></div>
<div class="d">+{s3["zh_t3"]-s2["zh_t3"]:.0f} 个百分点</div></div>
<div class="kpi"><div class="t">尾 10% 相对电平中位</div>
<div class="v">{s2["tail"]:.1f} → {s3["tail"]:.1f}<i>dB</i></div>
<div class="d">{s3["tail"]-s2["tail"]:+.1f} dB（更负 = 收得更干净）</div></div>
<div class="kpi"><div class="t">包络衰减时长中位</div>
<div class="v">{s2["fall"]:.0f} → {s3["fall"]:.0f}<i>ms</i></div>
<div class="d">推理端自带 300ms 下限</div></div>
</div>'''

    doc = f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>久留美 · 语录重念（kurumi_v3）</title><style>{CSS}</style></head><body>
<h1>久留美 · 语录重念　<span style="font-size:13px;color:#8c99a8;font-weight:400">kurumi_v3 · 单句原样呈现</span></h1>
<div class="sub">权重 <code>kurumi_v3_e12_s624.pth</code> + <code>kurumi_v3-e15.ckpt</code>，语气档 hot（294Hz 激动陈情、锚 <code>久留美_0027.wav</code>）。<br>
这次重训换掉了整条切句产线：训练集从 157 条 / 8 分 12 秒 → <b>291 条 / 17 分 54 秒</b>，
句末带标点比例 <b>2.5% → 91.4%</b>，句尾自然衰减 −15.3 → −32.0dB。<b>这一页就是那次重训在真实台词上的验收。</b></div>

<div class="ok"><b>一句话结论：句尾丢失这个病，修好了大半。</b><br>
日语 9 句「末三字念出率」<b>56% → 100%</b>（v2 有 4 句收尾被吞，v3 一句没有）；
中文 9 句 <b>33% → 78%</b>；平均字重合日语 91%→97%、中文 89%→88%（中文持平）。
v2 那批断得最狠的句子全都回来了：「人を殺したんだ。だが、俺は間違っていない」从 −6.7dB 收到 <b>−15.3dB</b>，
「怖がるな、これは技術的な調整だ、怖がるな」从 −6.3dB 到 <b>−12.3dB</b>，三句短喊的尾巴也都收干净了。</div>

{kpi}

<div class="warn"><b>但「念对」和「念完」是两件事，不能混着报。</b><br>
v3 的尾巴收得干净，不等于每个字都念对了。中文那 9 条里仍有两条是实打实的错：
<b>「先救香港，再救内地，放心吧」</b>被念成「仙女相干，再说那一句」（整句塌，ASR 判成日语 0.88，字重合只剩 10%）、
<b>「准没错」</b>念成「这没错」。这两条都照原样放在下面，没有挑好听的留。<br>
根因还是那条：训练语料全是日语，模型没有中文发音能力，跨语种是拿日语口音硬念，同音字会错。
<b>这是数据层的天花板，换 epoch、调 top_p 都压不下去。</b></div>

<div class="warn"><b>指标口径要说清，否则等于糊弄。</b><br>
· <b>尾 50ms 电平无效</b>：<code>inference_webui.py:904</code> 每次推理固定补 300ms 纯零，
所有输出末 50ms 都是 −240dBFS，两组一样，量不出差别。所以上表用的是
<b>尾 10% 相对句内 90 分位</b> 和 <b>5ms 包络衰减时长</b>，这两个才反映句尾本身的形状。<br>
· <b>衰减时长有 300ms 的硬下限</b>：那 300ms 纯零就是它，所以中位数 300 不代表「刚好收完」，
要看它有没有从 300 抬起来 —— v3 日语有 5 句抬到 310–355ms，说明句尾确实多了一段自然衰减被保留下来。<br>
· <b>ASR 字重合不是发音评分</b>：whisper 会把「不欺」听成「不弃」、「金不换」听成「金不買い」，
这类是识别误差不是模型错。所以每条都把转写原样贴出来（错字标橙、丢字标 ·），你自己听、自己判。</div>

<h2>一、18 条单句（每条都带 v2 对照）</h2>
<div class="sub" style="margin:2px 0 12px">每条三轨，从上到下：<b>v3 原样输出</b> → <b>v2 原样输出</b> → <b>v3 去气声版</b>。
两条原样输出是同锚、同 seed 序列、只换权重，差异只来自模型。<br>
比对前去掉标点、繁体折简体、「十八/三千」折成数字，只为不虚报错字。</div>
{"".join(blocks)}

<h2>二、逐句硬指标对照</h2>
<div class="sub" style="margin:2px 0 10px">时长变长通常说明尾巴多念出来了（v3 在日语上普遍长 0.1–0.6s），
但也有变长反而更差的（中文 03/04 的时长波动来自 seed 7 单跑，未做多 seed 重试）。</div>
<table>
<tr><th>句</th><th>文本</th><th>v2 时长</th><th>v3 时长</th><th>Δ</th><th>v2 末三字</th><th>v3 末三字</th><th>字重合</th></tr>
{"".join(trow)}
</table>

<h2>三、汇总</h2>
<table>
<tr><th>指标</th><th>kurumi_v2</th><th>kurumi_v3</th><th>说明</th></tr>
<tr><td>日语 9 句 末三字念出率</td><td>{s2["ja_t3"]:.0f}%</td><td><b>{s3["ja_t3"]:.0f}%</b></td><td>v2 丢 4 句尾巴，v3 全念出</td></tr>
<tr><td>中文 9 句 末三字念出率</td><td>{s2["zh_t3"]:.0f}%</td><td><b>{s3["zh_t3"]:.0f}%</b></td><td>v3 剩 2 条：lidaxiao zh 02/04</td></tr>
<tr><td>日语 平均字重合</td><td>{s2["ja_ra"]:.0f}%</td><td><b>{s3["ja_ra"]:.0f}%</b></td><td>「金不换」的日语意译修回来了</td></tr>
<tr><td>中文 平均字重合</td><td>{s2["zh_ra"]:.0f}%</td><td>{s3["zh_ra"]:.0f}%</td><td>持平 —— 中文受限于语料语种，重训帮不到</td></tr>
<tr><td>尾 10% 相对电平（中位）</td><td>{s2["tail"]:.1f}dB</td><td><b>{s3["tail"]:.1f}dB</b></td><td>越负越好；已归零的样本不计入</td></tr>
<tr><td>包络衰减时长（中位）</td><td>{s2["fall"]:.0f}ms</td><td>{s3["fall"]:.0f}ms</td><td>300ms 是推理端硬下限，不是句尾真实长度</td></tr>
<tr><td>气声：非周期度均值</td><td>—</td><td>{sum(r["b0"][0] for r in L)/len(L):.3f}</td><td>真人 0.584–0.632，仍偏高</td></tr>
<tr><td>气声：4-8k 占比均值</td><td>—</td><td>{sum(r["b0"][1] for r in L)/len(L):.1f}%（EQ 后 {sum(r["b1"][1] for r in L)/len(L):.1f}%）</td><td>真人 0.2–0.3%，压到一半</td></tr>
</table>

<h2>四、还剩下的问题</h2>
<div class="box">
<b>1. 中文发音（数据层，未解决）</b><br>
「先救香港，再救内地，放心吧」整句塌、「准没错」念成「这没错」。训练语料 291 条全是日语，
跨语种同音字错误的概率就是这个量级。唯一解法是补 1–2 小时中文干声重训，参数和提示词都改不动。<br><br>
<b>2. 气声重（后处理只能压一半）</b><br>
非周期度 {sum(r["b0"][0] for r in L)/len(L):.3f}（真人 0.58–0.63）。用 WORLD 压能降到 0.57–0.59，
但会咬字（「好汉」变「河」）；只用 4kHz 以上 −6dB 搁架则一个字不丢，代价是非周期度只到 ~0.68。
交付里两条都给：<code>lines_raw_v3</code> 原样、<code>lines_eq_v3</code> 去了高频嘶声。<br><br>
<b>3. 训练集还有天花板</b><br>
ep01 是拼接视频，72% 被两版 ASR 交叉校验判为音乐段编词而丢弃，最终只贡献 42 条。
17.9 分钟对于「稳定学到一个高频少女音的发音习惯」够用，但对中文、对气声细节还不够。<br><br>
<b>4. 单 seed 单跑</b><br>
18 条全部 seed 7 一把过（语速闸门 3.0–6.8 字/秒，零越界），没有做多 seed 择优。
某一句不行不代表这批权重不行，重跑换 seed 可能更好 —— 但那就是挑样本行为了，这里没做。</div>
</body></html>'''
    p = os.path.join(OUT, "语录重念_v3.html")
    open(p, "w", encoding="utf-8").write(doc)
    print("→", p)
    print(f"单句 {len(L)} 条 / v2 对照 {len(L2)} 条 / ASR {len(A)} + {len(A2)}")


if __name__ == "__main__":
    main()
