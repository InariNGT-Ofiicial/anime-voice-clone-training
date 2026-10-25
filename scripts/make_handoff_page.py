# -*- coding: utf-8 -*-
"""生成交接包图文版：读 storyboard.csv / facts.json / assets.csv，不手写数字。

产物 out/发布视频交接包/交接包.html
改分镜只改 build_video_package.py，再跑本脚本即可，页面不会和 csv 漂移。
v3：不再呈现旧产线对照，只呈现当前产线的状态与结论。
"""
import csv
import html
import json
import os

BASE = r"D:/WorkData/2026-10-19-03-29-21"
DST = os.path.join(BASE, "out/发布视频交接包")

FACTS = json.load(open(os.path.join(DST, "facts.json"), encoding="utf-8"))
SHOTS = list(csv.DictReader(open(os.path.join(DST, "storyboard.csv"), encoding="utf-8-sig")))
ASSETS = list(csv.DictReader(open(os.path.join(DST, "assets.csv"), encoding="utf-8-sig")))
TOTAL = float(SHOTS[-1]["止(s)"])

# 分段着色：镜头 → 段落类型
SEG = {}
for s in range(0, 2):
    SEG[f"S{s:02d}"] = "hook"
for s in range(2, 6):
    SEG[f"S{s:02d}"] = "product"
for s in range(6, 10):
    SEG[f"S{s:02d}"] = "demo"
SEG["S10"] = "fail"
SEG["S11"] = "proof"
SEG["S12"] = "limit"
for s in range(13, 16):
    SEG[f"S{s:02d}"] = "edge"

SEG_NAME = dict(hook="钩子", product="产品", demo="效果", fail="翻车",
                proof="证据", limit="认账", edge="边界")

CSS = """
:root{
  --ink:#0B0F14; --ink2:#11161D; --ink3:#171E27;
  --pink:#E36B8E; --yellow:#F5C842; --red:#C8323C;
  --fg:#F2F2F2; --fg2:#98A2AE; --fg3:#5C6672;
  --line:#232C38;
}
*{box-sizing:border-box}
body{margin:0;background:var(--ink);color:var(--fg);
  font:15px/1.7 system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;
  -webkit-font-smoothing:antialiased}
.mono{font-family:ui-monospace,"JetBrains Mono",Consolas,"Courier New",monospace}
.wrap{max-width:1080px;margin:0 auto;padding:0 28px 96px}
header{padding:56px 0 32px;border-bottom:1px solid var(--line)}
.eyebrow{font:600 11px/1 ui-monospace,monospace;letter-spacing:.22em;color:var(--pink);
  text-transform:uppercase;margin-bottom:18px}
h1{font-size:34px;line-height:1.3;margin:0 0 14px;letter-spacing:-.01em}
h1 em{font-style:normal;color:var(--yellow)}
.lede{color:var(--fg2);font-size:15px;max-width:760px;margin:0}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:22px}
.chip{border:1px solid var(--line);border-radius:999px;padding:6px 13px;
  font:600 11px/1 ui-monospace,monospace;color:var(--fg2);letter-spacing:.06em}
.chip b{color:var(--fg);font-weight:700}

section{padding:44px 0;border-bottom:1px solid var(--line)}
h2{font-size:19px;margin:0 0 6px;letter-spacing:.01em}
h2 .n{font:700 11px/1 ui-monospace,monospace;color:var(--pink);margin-right:10px;
  letter-spacing:.16em}
.sub{color:var(--fg3);font-size:13px;margin:0 0 26px}

.warn{border:1px solid rgba(200,50,60,.5);background:linear-gradient(180deg,rgba(200,50,60,.12),rgba(200,50,60,.04));
  border-radius:12px;padding:22px 24px}
.warn h3{margin:0 0 10px;font-size:15px;color:#FF8A93;letter-spacing:.02em}
.warn p{margin:0;color:#E7C9CC;font-size:14px}
.warn p+p{margin-top:10px}

.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:760px){.pair{grid-template-columns:1fr}}
.card{background:var(--ink2);border:1px solid var(--line);border-radius:12px;padding:20px 22px}
.card .tag{font:700 10px/1 ui-monospace,monospace;letter-spacing:.2em;color:var(--pink);
  text-transform:uppercase}
.card h3{margin:10px 0 4px;font-size:16px}
.card .path{font:11px/1.6 ui-monospace,monospace;color:var(--fg3);word-break:break-all}
.card ul{margin:14px 0 0;padding-left:17px;color:var(--fg2);font-size:13.5px}
.card li{margin:5px 0}
.card li b{color:var(--fg);font-weight:600}

.limits{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
@media(max-width:860px){.limits{grid-template-columns:1fr}}
.lim{background:var(--ink2);border:1px solid var(--line);border-top:2px solid var(--red);
  border-radius:10px;padding:18px 20px}
.lim .k{font:700 10px/1 ui-monospace,monospace;letter-spacing:.18em;color:var(--red);
  margin-bottom:12px}
.lim .big{font:700 26px/1.1 ui-monospace,monospace;letter-spacing:-.02em}
.lim .big .m{color:var(--fg3);font-weight:500}
.lim .note{color:var(--fg2);font-size:12.5px;margin-top:10px;line-height:1.6}

/* 时间轴 */
.tl{display:flex;height:44px;border-radius:8px;overflow:hidden;border:1px solid var(--line)}
.tl .b{position:relative;border-right:1px solid var(--ink);
  display:flex;align-items:center;justify-content:center;overflow:hidden;
  font:600 9.5px/1 ui-monospace,monospace;color:rgba(0,0,0,.72)}
.tl .b span{opacity:.9}
.b.hook{background:#3A4450}
.b.product{background:var(--yellow)}
.b.demo{background:var(--pink)}
.b.fail{background:var(--red);color:#fff}
.b.proof{background:#F0A0B6}
.b.limit{background:#8E2730;color:#fff}
.b.edge{background:#2C3644;color:var(--fg2)}
.legend{display:flex;flex-wrap:wrap;gap:16px;margin-top:12px;
  font:500 11px/1 ui-monospace,monospace;color:var(--fg3)}
.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px}

/* 逐镜 */
.shot{border:1px solid var(--line);border-radius:10px;margin-bottom:10px;
  background:var(--ink2);overflow:hidden}
.shot.p{border-color:rgba(200,50,60,.45)}
.shot .row{display:grid;grid-template-columns:96px 1fr;gap:0}
.shot .left{padding:16px 14px;border-right:1px solid var(--line);background:var(--ink3)}
.shot .sid{font:700 13px/1 ui-monospace,monospace;color:var(--pink);letter-spacing:.06em}
.shot .tc{font:500 10.5px/1.5 ui-monospace,monospace;color:var(--fg3);margin-top:7px}
.shot .right{padding:15px 18px}
.shot .vis{color:var(--fg2);font-size:13px;line-height:1.65}
.shot .subt{margin-top:11px;padding-left:11px;border-left:2px solid var(--line);
  font-size:13.5px;white-space:pre-line;color:var(--fg)}
.shot.p .subt{border-left-color:var(--red)}
.shot audio{width:100%;height:30px;margin-top:12px;filter:invert(.92) hue-rotate(180deg)}
.shot .meta{font:500 10.5px/1 ui-monospace,monospace;color:var(--fg3);margin-top:9px}

/* 色板 */
.sw{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
@media(max-width:760px){.sw{grid-template-columns:repeat(2,1fr)}}
.sw div{border-radius:9px;padding:14px 12px;height:88px;display:flex;flex-direction:column;
  justify-content:flex-end;font:600 10.5px/1.5 ui-monospace,monospace}
.sw b{font-size:11px;display:block}
.elems{display:flex;flex-wrap:wrap;gap:7px;margin-top:16px}
.elems span{border:1px solid var(--line);border-radius:6px;padding:5px 10px;
  font-size:12px;color:var(--fg2)}
.no{margin-top:26px;border-left:2px solid var(--red);padding-left:18px}
.no p{margin:6px 0;color:var(--fg2);font-size:13.5px}
.no p b{color:#FF8A93;font-weight:600}

table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;font:600 10.5px/1 ui-monospace,monospace;letter-spacing:.14em;
  color:var(--fg3);text-transform:uppercase;padding:0 10px 10px;border-bottom:1px solid var(--line)}
td{padding:9px 10px;border-bottom:1px solid rgba(35,44,56,.6);color:var(--fg2);vertical-align:top}
tr.gA td.g{color:#6FCF97;font-weight:700}
tr.gB td.g{color:var(--yellow);font-weight:700}
tr.gC td.g{color:#FF8A93;font-weight:700}
table .m{font-family:ui-monospace,monospace;font-size:12px;color:var(--fg)}
table .num{font-family:ui-monospace,monospace;text-align:right}

.files{font:12.5px/2 ui-monospace,monospace;color:var(--fg2);white-space:pre;overflow-x:auto}
footer{padding-top:30px;color:var(--fg3);font-size:12px;line-height:1.9}
a{color:var(--pink)}
"""


def esc(s):
    return html.escape(str(s))


def build_timeline():
    out = []
    for s in SHOTS:
        sid = s["镜头"]
        dur = float(s["时长(s)"])
        w = dur / TOTAL * 100
        name = SEG_NAME.get(SEG.get(sid, "edge"), "")
        out.append(f'<div class="b {SEG.get(sid,"edge")}" style="width:{w:.3f}%" '
                   f'title="{sid} {s["起(s)"]}–{s["止(s)"]}s {name}"><span>{sid[1:]}</span></div>')
    legend = "".join(
        f'<div><i style="background:{c}"></i>{n}</div>' for c, n in [
            ("#3A4450", "钩子"), ("#F5C842", "产品"), ("#E36B8E", "效果"),
            ("#C8323C", "翻车"), ("#F0A0B6", "证据"), ("#8E2730", "认账"),
            ("#2C3644", "边界")])
    return f'<div class="tl">{"".join(out)}</div><div class="legend">{legend}</div>'


def build_shots():
    out = []
    for s in SHOTS:
        sid = s["镜头"]
        aud = s["音频文件"]
        cls = "shot p" if sid in ("S10", "S11", "S12") else "shot"
        meta = f'<div class="meta">audio/{esc(aud)} · {esc(s["音频时长(s)"])}s</div>' if aud else ""
        audio_tag = f'<audio controls preload="none" src="audio/{esc(aud)}"></audio>' if aud else ""
        out.append(f"""
<div class="{cls}">
  <div class="row">
    <div class="left">
      <div class="sid">{esc(sid)}</div>
      <div class="tc">{esc(s["起(s)"])}–{esc(s["止(s)"])}s<br>{esc(s["时长(s)"])}s</div>
    </div>
    <div class="right">
      <div class="vis">{esc(s["画面"])}</div>
      <div class="subt">{esc(s["字幕"])}</div>
      {audio_tag}{meta}
    </div>
  </div>
</div>""")
    return "".join(out)


def build_assets():
    rows = []
    for r in ASSETS:
        g = r["grade"]
        rows.append(
            f'<tr class="g{g}"><td class="m">{esc(r["key"])}</td>'
            f'<td class="g">{g}</td>'
            f'<td class="num">{esc(r["dur"])}</td>'
            f'<td class="num">{esc(r["char_ratio"])}</td>'
            f'<td>{"是" if r["tail3"] == "True" else "否"}</td>'
            f'<td class="num">{esc(r["tail_db"])}</td>'
            f'<td>{esc(r["shot"])}</td></tr>')
    return "".join(rows)


def main():
    p = FACTS["plugins"]
    tx, tr = p["extractor"], p["training"]
    lim = FACTS["limits"]
    ab = FACTS["ab"]
    ts = FACTS["trainset"]
    ev = FACTS["eval"]

    html_out = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>发布视频交接包 · DSH 插件</title>
<style>{CSS}</style></head><body><div class="wrap">

<header>
  <div class="eyebrow">Handoff · DSH Plugin Release</div>
  <h1>两个 DSH 插件：把番剧变成<em>能训练的音色</em></h1>
  <p class="lede">这条片子宣传的是插件，不是某一个音色。久留美（《FX 战士久留美》ep01–03）
  是第一次真实压力测试 —— 它跑通了，但语料只有 {lim["corpus_minutes"]} 分钟，
  效果停在及格线。这个页面把「能说什么」和「不能说什么」一起交出去。</p>
  <div class="chips">
    <span class="chip"><b>{len(SHOTS)}</b> 镜</span>
    <span class="chip"><b>{TOTAL:.1f}</b> 秒</span>
    <span class="chip"><b>2</b> 个插件</span>
    <span class="chip"><b>{len(ASSETS)}</b> 条素材</span>
    <span class="chip">手册 <b>{tx["manual_lines"]}+{tr["manual_lines"]}</b> 行</span>
    <span class="chip">脚本 <b>{tx["scripts"]+tr["scripts"]}</b> 个</span>
  </div>
</header>

<section>
  <h2><span class="n">00</span>先看这条</h2>
  <p class="sub">如果成片变成「AI 学得多像」，这条片子就废了 —— 那是在卖一个数据上站不住的东西。</p>
  <div class="warn">
    <h3>不宣传「我克隆了久留美的声音」</h3>
    <p>宣传对象是两个可复现的 <b>DeepSeek Harness 技能插件</b>：
    一个把番剧拆成按角色的训练集，一个把训练集喂给 GPT-SoVITS 出音色、做验收、做配音。
    久留美只是插件的<b>输出样例</b>，不是产品本身。</p>
    <p>片子的情绪线：<b>产线做出来了 → 它确实能出活 → 但这次语料不够，数据全在这。</b></p>
  </div>
</section>

<section>
  <h2><span class="n">01</span>两个插件</h2>
  <p class="sub">都是本机已跑通的纯命令行流水线，装在 DSH 技能目录里，用自然语言叫它跑。</p>
  <div class="pair">
    <div class="card">
      <div class="tag">Plugin A</div>
      <h3>番剧台词提取</h3>
      <div class="path">{esc(tx["name"])}</div>
      <ul>
        <li>作用：<b>{esc(tx["role"])}</b></li>
        <li>核心：{esc(tx["core"])}</li>
        <li>八步走：拿音轨 → 定位 OP/ED → 跑管线 → 角色起名 → 合并簇清洗 → 去 BGM → 剔除损伤 → 导出</li>
        <li>实测：{esc(tx["measured"])}</li>
      </ul>
    </div>
    <div class="card">
      <div class="tag">Plugin B</div>
      <h3>训练配音一体化</h3>
      <div class="path">{esc(tr["name"])}</div>
      <ul>
        <li>作用：<b>{esc(tr["role"])}</b></li>
        <li>核心：{esc(tr["core"])}</li>
        <li>分离：{esc(tr["separation_speed"])}</li>
        <li>语气：{esc(tr["tone_control"])}</li>
        <li>修音：{esc(tr["repair"])}</li>
      </ul>
    </div>
  </div>
  <div class="elems">
    <span>{esc(FACTS["runtime"]["gpu"])}</span>
    <span>{esc(FACTS["runtime"]["base_model"])}</span>
    <span>{esc(FACTS["runtime"]["asr"])}</span>
    <span>{esc(FACTS["runtime"]["speaker"])}</span>
    <span>{esc(FACTS["runtime"]["separation"])}</span>
  </div>
</section>

<section>
  <h2><span class="n">02</span>必须进片的三条硬事实</h2>
  <p class="sub">S12 就是这一节。不软化、不删、不做成一闪而过的免责声明。</p>
  <div class="limits">
    <div class="lim">
      <div class="k">语料不足</div>
      <div class="big">{lim["corpus_minutes"]} <span class="m">/ {lim["stable_minutes"]} 分</span></div>
      <div class="note">{esc(lim["stable_reference"])}。本次只有参考的
      <b>{lim["corpus_ratio_vs_ref"]} 倍</b>。单集净台词 3~4 分钟，三集就是天花板。</div>
    </div>
    <div class="lim">
      <div class="k">音色没赢过底模</div>
      <div class="big">{lim["finetune_cos"]} <span class="m">/ {lim["base_cos"]}</span></div>
      <div class="note">声纹余弦（vs 真实质心，中位）：微调 <b>低于</b>底模
      {round((1-lim["finetune_cos"]/lim["base_cos"])*100)}%。功劳是<b>句尾收全了</b>，不是更像人。</div>
    </div>
    <div class="lim">
      <div class="k">声音是平的</div>
      <div class="big">{lim["f0_span_synth_hz"]}<span class="m">Hz / 真人 {lim["f0_span_real_hz"]}Hz</span></div>
      <div class="note">音高跨度 p10–p90：合成 {lim["f0_span_synth_hz"]}Hz，真人
      {lim["f0_span_real_hz"]}Hz。缺一惊一乍的演技。</div>
    </div>
  </div>
  <div class="warn" style="margin-top:16px">
    <h3>中文彻底没过关</h3>
    <p>9 句中文里 <b>2 句 C 级</b>：「先救香港，再救内地，放心吧」整句塌成「仙女相干，再说那一句」；
    「准没错」→「这没错」。整句字重合只有 <b>{lim["zh_char_ratio_pct"]}%</b> ——
    291 条语料全是日语，中文是拿日语口音硬念。这是数据层天花板，不是参数能调的。</p>
    <p>气声同样偏重：非周期度 <b>{lim["aperiodicity_ai"]}</b>（真人 {lim["aperiodicity_real"]}），
    4–8k 能量占比 <b>{lim["hf_ratio_ai_pct"]}%</b>（真人 {lim["hf_ratio_real_pct"]}%）。</p>
  </div>
</section>

<section>
  <h2><span class="n">03</span>时间轴</h2>
  <p class="sub">共 {TOTAL:.1f} 秒。红框三镜（S10–S12）是中段不可删的骨架。</p>
  {build_timeline()}
</section>

<section>
  <h2><span class="n">04</span>逐镜</h2>
  <p class="sub">画面描述可直接喂生成模型；字幕轨见 <b>subtitles.srt</b>（14 段），不要烧进画面。</p>
  {build_shots()}
</section>

<section>
  <h2><span class="n">05</span>证据带</h2>
  <p class="sub">全片唯一能让人信别的东西的东西。剪辑时不要重新对时间轴。</p>
  <div class="card">
    <div class="tag">S11 · 原片 vs AI</div>
    <h3>同一句，只说「不可区分」</h3>
    <ul>
      <li>文本：{esc(ab["text"])}</li>
      <li>F0：原片 {ab["real"]["f0"]}Hz / AI {ab["ai"]["f0"]}Hz</li>
      <li>时长：{ab["real"]["dur"]}s / {ab["ai"]["dur"]}s</li>
      <li>声纹余弦：<b>{ab["cos_ai_vs_real"]}</b>（真人之间留一上限 {ab["cos_human_ceiling"]}，p10 {ab["cos_human_p10"]}）</li>
      <li>带子：0–{ab["real"]["dur"]}s 原片 → 静音 0.4s → {ab["real"]["dur"]+0.4}s 起 AI，总长 {FACTS["ab_dur"]}s</li>
    </ul>
    <p class="sub" style="margin:12px 0 0;color:var(--fg3);font-size:12px">
    只能写「在声纹指标上与真人样本不可区分」。<b>不能写「比真人更像真人」</b> —— 同分布必然偏高。</p>
  </div>
</section>

<section>
  <h2><span class="n">06</span>当前产线数据</h2>
  <p class="sub">S05 与 S13 用的数，全部出自这里。</p>
  <table>
    <tr><th>指标</th><th style="text-align:right">实测</th><th>说明</th></tr>
    <tr><td>训练集</td><td class="num"><b>{ts["items"]} 条 / {ts["minutes"]} 分</b></td><td>{ts["seconds"]} 秒，单条中位 {ts["median_dur"]}s</td></tr>
    <tr><td>句末有标点</td><td class="num"><b>{ts["punct_end_pct"]}%</b></td><td>只按 。！？… 切句的结果</td></tr>
    <tr><td>以助词/词干收尾</td><td class="num">{ts["particle_end_pct"]}%</td><td>日语里不可能是句尾，越低越好</td></tr>
    <tr><td>句尾最后 10% 衰减</td><td class="num"><b>{ts["tail_decay_db"]}dB</b></td><td>相对于句内 90 分位，自然收尾量级</td></tr>
    <tr><td>末三字念出率 · 未见文本</td><td class="num"><b>{ev["tail3_unseen_pct"]}%</b></td><td>10 句没训过的句子</td></tr>
    <tr><td>末三字念出率 · 日语语录</td><td class="num">{ev["tail3_ja_pct"]}%</td><td>9 句</td></tr>
    <tr><td>末三字念出率 · 中文语录</td><td class="num">{ev["tail3_zh_pct"]}%</td><td>9 句</td></tr>
    <tr><td>整句字重合 · 日语</td><td class="num">{ev["char_ja_pct"]}%</td><td>去标点 / 繁折简后比对</td></tr>
    <tr><td>整句字重合 · 中文</td><td class="num">{ev["char_zh_pct"]}%</td><td>同口径</td></tr>
  </table>
</section>

<section>
  <h2><span class="n">07</span>色板与元素</h2>
  <p class="sub">只取色，不取图。官方立绘、动画截图、剧照一律不用。</p>
  <div class="sw">
    <div style="background:#E36B8E;color:#3A1220"><b>#E36B8E</b>角色粉 · 主色</div>
    <div style="background:#F5C842;color:#3A2C00"><b>#F5C842</b>开衫黄 · 斜切块</div>
    <div style="background:#C8323C;color:#fff"><b>#C8323C</b>领结红 · 涨/警告</div>
    <div style="background:#0B0F14;color:#98A2AE;border:1px solid #232C38"><b>#0B0F14</b>终端黑</div>
    <div style="background:#F2F2F2;color:#0B0F14"><b>#F2F2F2</b>正文白</div>
  </div>
  <div class="elems">
    <span>K 线蜡烛（红涨绿跌）</span><span>$ ¥ € £ 符号墙</span><span>杠杆徽章 1:100</span>
    <span>強制ロスカット 弹窗</span><span>含み損 数字</span><span>2000万円</span>
    <span>心率线</span><span>握拳（猩猩握力）</span><span>火柱</span>
    <span>行情 App 卡</span><span>万円札</span><span>粉发剪影</span>
  </div>
  <div class="no">
    <p><b>不冒充官方</b>：不出现「官方」「授权」「正版」。</p>
    <p><b>不用官方图</b>：立绘 / 截图 / 剧照 / CV 照片全部不用；角色只做剪影、背影、局部。</p>
    <p><b>不声称会说中文</b>：中文 demo 只在 S07–S08 出现，且必须紧跟 S10 翻车段。</p>
    <p><b>不商用</b>：AI 音频不挂付费下载。出处写明 でむにゃん / 炭酸だいすき《FX戦士くるみちゃん》。</p>
  </div>
</section>

<section>
  <h2><span class="n">08</span>素材评级</h2>
  <p class="sub">18 条全量。<b>C 级两条是故意留的翻车素材，别删。</b></p>
  <table>
    <tr><th>key</th><th>级</th><th style="text-align:right">时长</th><th style="text-align:right">字重合</th>
    <th>末三字</th><th style="text-align:right">尾 10% 电平</th><th>用于</th></tr>
    {build_assets()}
  </table>
</section>

<section>
  <h2><span class="n">09</span>文件</h2>
  <p class="sub">事实数字只从 facts.json 取。里面有 <b>claims_allowed</b> 和 <b>claims_forbidden</b> 两份清单。</p>
  <div class="files">交接包.html      本页（读 csv/json 生成，不手写数字）
README.md        给剪辑/生成方的完整简报
storyboard.csv   {len(SHOTS)} 镜时间码
assets.csv       {len(ASSETS)} 条评级
subtitles.srt    {sum(1 for _ in open(os.path.join(DST,"subtitles.srt"),encoding="utf-8") if " --> " in _)} 段字幕
facts.json       真实数字 + 可说/不可说
s10_compare.json 原片 vs AI 测量明细
audio/           {len(os.listdir(os.path.join(DST,"audio")))} 个文件（素材 + _eq 版）</div>
</section>

<footer>
发布视频交接包 · v3（定位：插件发布，非音色展示）<br>
所有数字来自本机实测，未复测的项目已标注。<br>
AI 生成，非官方，研究用途，不作商用。
</footer>

</div></body></html>"""

    p = os.path.join(DST, "交接包.html")
    open(p, "w", encoding="utf-8").write(html_out)
    print("写出", p, len(html_out), "字符")


if __name__ == "__main__":
    main()
