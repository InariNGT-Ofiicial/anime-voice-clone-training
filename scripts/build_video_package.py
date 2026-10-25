# -*- coding: utf-8 -*-
"""搭发布视频交接包 v3。主题：两个 DSH 插件（番剧台词提取 + 训练配音一体化），
久留美降级为「第一次真实压力测试」的验证用例 —— 语料不足的结论必须进片。

v3 相对 v2：不再讲路线迭代史，只呈现当前产线的状态与结论。
删掉旧新对比镜、assets 的 v2 列、facts 的 old_route；16 镜 / 81.9s。

产物目录 D:/WorkData/2026-10-19-03-29-21/out/发布视频交接包/
  audio/          按镜头号命名的音频（raw + eq 两版）
  assets.csv      18 条语录全量评级
  storyboard.csv  逐镜表（16 镜 / 81.9s）
  subtitles.srt   可直接导入剪辑软件
  facts.json      真实数字 + 可说 / 不可说清单（文案只能引这里）
"""
import csv
import json
import os
import shutil

import numpy as np
import soundfile as sf

BASE = r"D:/WorkData/2026-10-19-03-29-21"
SRC = os.path.join(BASE, "out/久留美_语录复刻")
DST = os.path.join(BASE, "out/发布视频交接包")
AUD = os.path.join(DST, "audio")
TMP = os.path.join(DST, "_work")

# 分镜里用到的音频：镜头号 → (来源子目录, key, 说明)
PICKS = [
    ("s03_hook",        "lines_raw_v3", "dingxie_ja_04", "爆仓时那句「技术性调整」"),
    ("s06_dingxie_ja",  "lines_raw_v3", "dingxie_ja_02", "丁蟹自辩（日语）"),
    ("s07_dingxie_zh",  "lines_raw_v3", "dingxie_zh_01", "丁蟹信条（中文，字重合 100%）"),
    ("s08_lidaxiao_zh", "lines_raw_v3", "lidaxiao_zh_01", "李大霄（中文，字重合 100%）"),
    ("s09_lidaxiao_ja", "lines_raw_v3", "lidaxiao_ja_03", "三千点能守住（日语）"),
    ("s10_fail_zh",     "lines_raw_v3", "lidaxiao_zh_02", "★ 翻车素材：整句塌成「仙女相干」"),
    ("s13_ender_ja",    "lines_raw_v3", "lidaxiao_ja_04", "听我的准没错（收尾）"),
    ("s11_ab_compare",  None,           None,             "原片 vs AI 同句（合成带）"),
]

# ---------------------------------------------------------------------------
# 分镜：(编号, 起, 止, 画面, 字幕, 音频)
# ---------------------------------------------------------------------------
SHOTS = [
    ("S00", 0.0, 2.5,
     "纯黑。中央一行等宽小字淡入，字距拉开。右下角常驻角标「AI 生成 · 非官方」。",
     "3 集番剧 → 一个能用的音色，要几步？", None),

    ("S01", 2.5, 7.0,
     "左三分之一是一集番剧的波形缩略图（灰、低透明度）。右侧依次砸下 6 个红色标签，"
     "每个标签落下时波形对应位置抖动一下：「BGM」「OP/ED 歌词」「群杂」"
     "「旁白 / 内心独白」「音效」「whisper 幻觉」。全部砸完后整条波形被一道白线扫过、变干净。",
     "难的不是训练。是把番剧洗干净。", None),

    ("S02", 7.0, 10.0,
     "标题卡。粉底 #E36B8E + 黄色斜切色块 #F5C842；中央嵌一块交易终端黑 #0B0F14 的窗口。"
     "主标两行，等宽副标在下方。窗口标题栏写 `dsh://skills`。",
     "两个 DSH 插件\n番剧台词提取 · 训练配音一体化", None),

    ("S03", 10.0, 16.5,
     "插件 A。画面左 1/3 竖排八个小方块，逐个点亮（拿音轨 / 定位 OP·ED / 跑管线 / "
     "角色起名 / 合并簇清洗 / 去 BGM / 剔除损伤 / 导出训练集）。右 2/3 是三层拦截示意："
     "VAD 语音块 → cam++ 声纹散点分成彩色簇 → 词级时间戳对齐成一行行字幕。"
     "被拦下的歌词与群杂在散点图里变灰淡出。左下角小字「550 行手册 / 17 个脚本」。",
     "VAD 定边界 → cam++ 声纹认人 → 词级时间戳对齐\n"
     "三层拦截：歌词 / 群杂 / 幻觉台词", None),

    ("S04", 16.5, 23.0,
     "插件 B。一条横向流水线，四个方块从左往右推进，每块内部有迷你动效："
     "① 整集波形（蓝）与干声波形（粉）叠化；② 时间轴上每 120s 插一根提示词旗子；"
     "③ 一条长句沿 。！？ 断成几段、每段尾部拉出自然衰减曲线；"
     "④ 两个刻度盘：「声纹 0.55」「F0 180Hz」。右下角小字「762 行手册 / 29 个脚本」。",
     "整集分离 2.15× 实时 → 分块 ASR 每 120s 重注标点\n"
     "只认 。！？ 切句 → 声纹 0.55 + F0 ≥180Hz 双闸门", None),

    ("S05", 23.0, 25.5,
     "数据条。三条横条从左侧生长到目标长度，数字在右端从 0 滚到目标值，等宽字体。",
     "291 条整句 / 17.9 分钟 / 句末有标点 91.4%", None),

    ("S06", 25.5, 31.5,
     "台词卡。左半屏是抽象剪影（港片法庭意象：栏杆、光柱、一个背对镜头的人影），"
     "不要真人剧照、不要官方立绘。右半屏日文大字 + 中文译小字，逐词高亮。"
     "顶部一枚小标签：「插件 B 输出 · seed 7 · 锚 0015」。",
     "人を殺したんだ。だが、俺は間違っていない。\n我杀了人。但我没做错。",
     "s06_dingxie_ja"),

    ("S07", 31.5, 35.2,
     "中文 demo。深色底，字幕居中。右侧浮一枚绿色小徽章「字面重合 100%」。",
     "人善人欺天不欺，人恶人怕天不怕。", "s07_dingxie_zh"),

    ("S08", 35.2, 38.2,
     "中文 demo 2。背景换成指数分时线，红色向上，右下角标「3000」。",
     "国家队在这里，不要慌，不要慌！", "s08_lidaxiao_zh"),

    ("S09", 38.2, 44.9,
     "日语 demo 2。屏幕下半屏是分时线，红色拉升，与「守住三千点」呼应。"
     "画面上方一条细进度条显示当前读到第几个词。",
     "まず香港が立ち直れば、内地は問題ない。三千ポイントは守れる！\n"
     "先救香港起来之后，内地没问题，三千点能守住！", "s09_lidaxiao_ja"),

    ("S10", 44.9, 50.7,
     "★ 翻车段。字幕先正常打出原文，停 0.6s，然后一道红色斜线划掉，"
     "切出 AI 实际念的内容（更大字号）。右下角弹出小窗：「ASR 置信度 0.88 · 判为日语」。"
     "不要剪掉这段，它是全片可信度的来源。",
     "先救香港，再救内地，放心吧！\n→ AI：「仙女相干，再说那一句。」", "s10_fail_zh"),

    ("S11", 50.7, 59.8,
     "左右分屏对比。左「原片」右「AI」，先亮左边，4.58s 处切右边，中间 0.4s 静音。"
     "下半屏常驻三行硬指标，等宽字体，不随音频变化。",
     "同一句：強制ロスカットは、一瞬でも基準に達したらアウト。\n"
     "F0　原片 253Hz / AI 255Hz\n声纹余弦　0.807（真人之间上限 0.783）\n时长　4.18s / 4.34s",
     "s11_ab_compare"),

    ("S12", 59.8, 68.3,
     "★★ 局限卡。深色底。三行标题逐条出现，每行前面一个红色负号，数字用等宽字体放大。"
     "第一行出现时整屏轻微降饱和；最后一行出现后，屏幕中央压一行白字。"
     "这段是全片的道德支点，不要做成一闪而过的免责声明。",
     "语料不够，就是练不好\n"
     "17.9 分钟 · 对标成功案例 27.2 分钟\n"
     "音色没超过底模（0.655 vs 0.678）\n"
     "音高跨度 17Hz · 真人 154Hz —— 声音平", None),

    ("S13", 68.3, 73.3,
     "能力边界表。四行逐行点亮，每行左边是语料量、右边是能做到的事。"
     "第三行「25 分以上」处画一道虚线，标注「本次在这里：17.9」。",
     "2 集 8 分：像，但句尾丢音\n3 集 17.9 分：句尾收全，声音还是平\n"
     "25 分以上：稳定，可日常用\n38 分以上：才有情绪", None),

    ("S14", 73.3, 76.6,
     "收尾台词。K 线全屏拉成一条向上的阳线（红），字幕居中。",
     "俺の言うことを聞けば、間違いない！\n你们听我的，准没错！", "s13_ender_ja"),

    ("S15", 76.6, 81.9,
     "声明卡。深色底，白字小号，逐行淡入。最后一行 CTA 放大并加下划线。",
     "两个插件都在 DSH 技能目录，装完直接对它说「把这部番训成音色」\n"
     "只用公开播出音频，研究用途，不作商用；非官方，与制作委员会无关\n"
     "原作出处：でむにゃん / 炭酸だいすき《FX戦士くるみちゃん》\n"
     "—— 下一版攻中文。你想先听谁讲中文？", None),
]

# SRT 只放要当字幕念的内容；指标行、表格、声明都是画面字，不进口播轨
SRT_OVERRIDE = {
    "S11": "同一句：強制ロスカットは、一瞬でも基準に達したらアウト。",
    "S12": "语料不够，就是练不好。17.9 分钟，对标成功案例 27.2 分钟。",
    "S13": "",
    "S15": "",
}


def shelf(x, sr, f_at=4000.0, gdb=-6.0, gdb_mid=-2.0):
    """4kHz 以上 −6dB 搁架，1k–4k 线性过渡。时间轴不动，只改频响。"""
    X = np.fft.rfft(x)
    fr = np.fft.rfftfreq(len(x), 1.0 / sr)
    g = np.ones_like(fr)
    m1 = (fr > 1000) & (fr <= f_at)
    g[m1] = np.linspace(1.0, 10 ** (gdb_mid / 20), m1.sum())
    m2 = (fr > f_at) & (fr <= 8000)
    g[m2] = np.linspace(10 ** (gdb_mid / 20), 10 ** (gdb / 20), m2.sum())
    g[fr > 8000] = 10 ** (gdb / 20)
    return np.fft.irfft(X * g, n=len(x)).astype(np.float32)


def rd(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    return x.mean(1), sr


def load_json(name):
    return json.load(open(os.path.join(SRC, name), encoding="utf-8"))


def main():
    os.makedirs(AUD, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    L = {r["key"]: r for r in load_json("lines_single_v3.json")}
    A = {r["key"]: r for r in load_json("lines_asr_v3.json")}

    # 0) 清掉上一版遗留的路线对比带（v3 不再讲路线迭代）
    for f in ("s12_tailfix_ab.wav", "s12_tailfix_ab_eq.wav"):
        p = os.path.join(AUD, f)
        if os.path.exists(p):
            os.remove(p)

    # 1) 按镜头号拷音频（raw + eq）
    for shot, sub, key, _ in PICKS:
        if sub is None:
            continue
        shutil.copy2(os.path.join(SRC, sub, key + ".wav"), os.path.join(AUD, f"{shot}.wav"))
        eq = os.path.join(SRC, "lines_eq_v3", key + ".wav")
        if os.path.exists(eq):
            shutil.copy2(eq, os.path.join(AUD, f"{shot}_eq.wav"))

    # 2) 原片 / AI 同句：单文件在 audio/ 就借来拼，否则从 AB 带切
    for f in ("s10_orig_real.wav", "s10_ai_same_text.wav"):
        p = os.path.join(AUD, f)
        if os.path.exists(p):
            shutil.move(p, os.path.join(TMP, f))
    ab_p = os.path.join(AUD, "s11_ab_compare.wav")
    if not all(os.path.exists(os.path.join(TMP, f))
               for f in ("s10_orig_real.wav", "s10_ai_same_text.wav")):
        if not os.path.exists(ab_p):
            raise SystemExit("缺 s10_orig_real.wav / s11_ab_compare.wav，先跑 make_compare_audio.py")
        x, sr = rd(ab_p)
        sf.write(os.path.join(TMP, "s10_orig_real.wav"), x[:int(4.18 * sr)], sr)
        sf.write(os.path.join(TMP, "s10_ai_same_text.wav"), x[int(4.58 * sr):], sr)

    # 3) S11：原片 + 0.4s 静音 + AI
    xr, sr = rd(os.path.join(TMP, "s10_orig_real.wav"))
    xa, sr2 = rd(os.path.join(TMP, "s10_ai_same_text.wav"))
    if sr2 != sr:
        from scipy.signal import resample_poly
        xa = resample_poly(xa, sr, sr2).astype(np.float32)
    gap = np.zeros(int(0.4 * sr), dtype=np.float32)
    sf.write(os.path.join(AUD, "s11_ab_compare.wav"), np.concatenate([xr, gap, xa]), sr)
    sf.write(os.path.join(AUD, "s11_ab_compare_eq.wav"),
             np.concatenate([shelf(xr.astype(np.float64), sr), gap,
                             shelf(xa.astype(np.float64), sr)]), sr)
    ab_dur = round((len(xr) + len(gap) + len(xa)) / sr, 3)
    for f in ("s10_orig_real.wav", "s10_ai_same_text.wav"):
        shutil.copy2(os.path.join(TMP, f), os.path.join(AUD, f))

    # 4) 全量素材评级（18 条，只看当前产线）
    rows = []
    for k in sorted(L):
        r, a = L[k], A[k]
        ratio = a["ratio"]
        if a["tail3"] and ratio >= 0.90:
            g = "A"
        elif a["tail3"] and ratio >= 0.80:
            g = "B"
        else:
            g = "C"
        used = next((s for s, sub, kk, _ in PICKS if kk == k), "")
        rows.append(dict(
            key=k, qid=r["qid"], lang=r["lang"], idx=r["idx"], text=r["text"],
            dur=r["dur"], core=r["core"], tail_db=r["tail_db"], tail_fall=r["tail_fall"],
            asr_forced=a["forced"], char_ratio=round(ratio, 3), tail3=a["tail3"],
            grade=g, shot=used, file=f"audio/{used}.wav" if used else "",
        ))
    with open(os.path.join(DST, "assets.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 5) 分镜表
    with open(os.path.join(DST, "storyboard.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["镜头", "起(s)", "止(s)", "时长(s)", "画面", "字幕", "音频文件", "音频时长(s)"])
        for sid, t0, t1, vis, sub, aud in SHOTS:
            ap = os.path.join(AUD, aud + ".wav") if aud else ""
            ad = round(sf.info(ap).duration, 2) if ap and os.path.exists(ap) else ""
            w.writerow([sid, t0, t1, round(t1 - t0, 1), vis, sub, aud + ".wav" if aud else "", ad])

    # 6) SRT
    def ts(t):
        h, m, s = int(t // 3600), int(t % 3600 // 60), t % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")

    srt, n = [], 0
    for sid, t0, t1, vis, sub, aud in SHOTS:
        txt = SRT_OVERRIDE.get(sid, sub)
        if not txt:
            continue
        n += 1
        srt.append(f"{n}\n{ts(t0)} --> {ts(t1)}\n{txt}\n\n")
    open(os.path.join(DST, "subtitles.srt"), "w", encoding="utf-8").write("".join(srt))

    # 7) facts.json —— 下游写文案只能引这里的数
    cmp_p = os.path.join(DST, "s10_compare.json")
    if not os.path.exists(cmp_p):
        cmp_p = os.path.join(AUD, "s10_compare.json")
    cmp_ = json.load(open(cmp_p, encoding="utf-8"))
    dst_cmp = os.path.join(DST, "s10_compare.json")
    if os.path.abspath(cmp_p) != os.path.abspath(dst_cmp):
        shutil.copy2(cmp_p, dst_cmp)

    facts = dict(
        topic="DSH 插件发布：番剧台词提取 + GPT-SoVITS 训练配音一体化",
        demo_case="《FX 战士久留美》TV 动画 ep01-ep03（验证用例，不是本片主角）",
        plugins=dict(
            extractor=dict(
                name="anime-voice-line-extractor", role="番剧 → 按角色拆台词 / 干声 / 训练集",
                manual_lines=550, scripts=17,
                core="VAD 定边界 → cam++ 声纹聚类认人 → 词级时间戳对齐，三层幻觉拦截",
                steps=8,
                measured="EP01（29:07）run 148 条 / 10 簇 / 172s → refine 94 条 / 241.3s；"
                         "三集定版训练集 157 条 / 492.4s",
            ),
            training=dict(
                name="anime-voice-clone-training", role="整集 → 训练集 → GPT-SoVITS 微调 → 验收 → 配音",
                manual_lines=762, scripts=29,
                core="整集分离 → 带标点 ASR（分块重注）→ 只按标点切句 → 声纹 0.55 + F0 180Hz 筛句",
                separation_speed="2.15x 实时（整集直接喂，不打包）",
                tone_control="5 档参考锚（calm/daily/tense/hot/shout），F0 基线近似线性传递，偏差 ≤9%",
                repair="WORLD 只改 F0、包络原样复用（repitch_world.py）",
            ),
        ),
        runtime=dict(
            gpu="RTX 5060 Laptop 8GB", base_model="GPT-SoVITS v2",
            asr="faster-whisper large-v3 (int8_float16)",
            speaker="cam++ 16k-common", separation="MSST bs_roformer AliceN (SDR 20.4440)",
            host="DeepSeek Harness（技能根与 WorkBuddy 共用，junction 双向）",
        ),
        trainset=dict(items=291, seconds=1074, minutes=17.9, median_dur=2.94,
                      punct_end_pct=91.4, particle_end_pct=2.4, tail_decay_db=-32.0),
        eval=dict(tail3_ja_pct=100, tail3_zh_pct=78, char_ja_pct=97, char_zh_pct=88,
                  tail3_unseen_pct=90),
        ab=cmp_,
        models=dict(sovits="kurumi_v3_e12_s624.pth", gpt="kurumi_v3-e15.ckpt",
                    base="GPT-SoVITS v2 (s2G2333k / s1bert25hz-5kh-longer-epoch12)"),
        ab_dur=ab_dur,
        # ★ 语料不足的硬证据，必须进片
        limits=dict(
            corpus_minutes=17.9,
            stable_minutes=27.19,
            stable_reference="同机成功案例 yoshino 27.19 分钟 / 383 条",
            corpus_ratio_vs_ref=round(17.9 / 27.19, 2),
            finetune_cos=0.655, base_cos=0.678,
            cos_note="声纹余弦（vs 真实质心，中位）：微调 0.655 < 底模 0.678，音色没有超过底模。"
                     "本次 17.9 分钟这批声纹/F0 未复测，硬证据只有末三字念出率",
            f0_span_synth_hz=17, f0_span_real_hz=154,
            f0_note="合成音高跨度 17Hz，真人 154Hz —— 声音平，缺一惊一乍的演技",
            zh_char_ratio_pct=88,
            zh_note="中文 9 句里 2 句 C 级（仙女相干 / 这没错），整句字重合 88%；跨语种是数据层天花板",
            aperiodicity_ai=0.70, aperiodicity_real="0.58~0.63",
            hf_ratio_ai_pct=1.8, hf_ratio_real_pct="0.2~0.3",
            per_episode_minutes="单集净台词 3~4 分钟，EP03 仅 1.25 分",
            asr_homophone_pct=10,
        ),
        claims_allowed=[
            "两个插件把「番剧 → 训练集 → 微调 → 配音 → 验收」串成一条可复现的命令行流水线",
            "当前产线训练集 291 条整句，句末有标点 91.4%，末三字念出率 90%",
            "在声纹指标上，AI 与真人样本不可区分（余弦 0.807，真人之间留一上限 0.783）",
            "本次语料 17.9 分钟不足，效果只到及格线；中文完全没过关",
        ],
        claims_forbidden=[
            "不能说「微调让音色更像真人」——实测 0.655 < 底模 0.678",
            "不能说「比真人更像真人」——0.807 是同分布导致偏高，不能那么读",
            "不能说「会说中文」——9 句中文里 2 句 C 级，整句字重合 88%",
            "不能说「开箱即用 / 一键」——35+ 个坑，ASR 同音字约 10%，定版前必须人耳校对",
            "不能说「官方」或使用官方立绘、剧照、录音",
        ],
        disclaimer="AI 生成，非官方；音色仅作技术演示，不作商用",
    )
    json.dump(facts, open(os.path.join(DST, "facts.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print(f"audio: {len(os.listdir(AUD))} 个文件")
    print("S11 AB 带", ab_dur, "s")
    print("分镜", len(SHOTS), "镜，总时长", SHOTS[-1][2], "s")
    print("SRT 段数", n)


if __name__ == "__main__":
    main()
