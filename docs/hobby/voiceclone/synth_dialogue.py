"""双人对话合成 (f5-tts-mlx): 模型只加载一次, 逐句合成, 每句用 ASR 回识别质检.

用法: python synth_dialogue.py <文稿.md> <输出.wav> [质检报告.txt]

文稿格式: 以 "wendao：" / "yufei：" (音色名 + 冒号) 开头的行是台词, 其余行忽略.
音色目录: 与本脚本同级上级的 voices/<名字>/ (ref.wav + ref.txt), 与 voice.sh add 注册的一致.

合成方式与 voiceclone/say.py 相同 (逐句估算时长 -> sample -> 拼接), 另外做了:
  - 句首/句尾静音裁剪, 换人说话时停顿稍长
  - 每句合成后用 mlx_whisper 回识别做逐字比对, 并从波形上检查停顿位置和句首起头; 不合格就换 seed 重试, 取最好的一次
  - 断点续跑: 已合格的句子缓存在 <输出.wav>.parts/ 里, 重跑时直接复用; 不合格的句子每次重跑默认重新合成一次
    (设 RETRY_FAILED=0 则沿用上次的结果, 不再重试)
"""
import difflib
import glob
import hashlib
import json
import os
import re
import sys
import time

import jieba
import mlx.core as mx
import mlx_whisper
import numpy as np
import soundfile as sf
from pypinyin import Style, lazy_pinyin

from f5_tts_mlx.cfm import F5TTS
from f5_tts_mlx.utils import convert_char_to_pinyin

SR = 24_000
HOP = 256
TARGET_RMS = 0.1
MARGIN = float(os.environ.get("MARGIN", "1.0"))       # 估算时长的余量. 不要留大: 时间多了模型会用停顿去填, 出现词内停顿
PAD_SEC = float(os.environ.get("PAD_SEC", "0.2"))     # 参考音频末尾补的静音
TAIL_SEC = float(os.environ.get("TAIL_SEC", "0.3"))   # 补静音后模型会晚开口一段时间, 估算时长需另加的余量 (模型会把语音一直说到缓冲区末尾, 余量不宜大)
GAP_SEC = 0.30                                        # 同一人两句之间的停顿
TURN_GAP_SEC = 0.55                                   # 换人说话时的停顿
SEEDS = [42, 7, 2024, 99, 1234, 88, 314, 56]
# 一个候选只要不缺实词、没有词内停顿就算合格; 但先试满 PERFECT_TRIES 个 seed, 看能不能找到一个连语气词都不缺的
PERFECT_TRIES = int(os.environ.get("PERFECT_TRIES", "3"))
MAX_TRIES = int(os.environ.get("MAX_TRIES", "1"))       # 每句最多合成几次 (默认 1 次: 合成很慢, 不合格也不重试)
RETRY_FAILED = os.environ.get("RETRY_FAILED", "1") != "0"   # 重跑时是否重新合成之前不合格的句子 (设为 0 则直接沿用上次的结果)
RECHECK = os.environ.get("RECHECK", "1") != "0"             # 重跑时是否用当前质检规则重新检查已缓存的句子 (设为 0 则直接复用)
PAUSE_MS = float(os.environ.get("PAUSE_MS", "130"))    # 多长的静音算"停顿"
# 句首的这些词之后, 口语里本来就会自然停顿一下, 不算词内停顿
OK_PAUSE_AFTER = ("那么", "所以呢", "所以", "不过", "可是", "后来", "当时", "然后", "而且", "好了", "好吧", "对啊")
FREE_PAUSE_SEC = float(os.environ.get("FREE_PAUSE_SEC", "0.25"))  # 不在标点位置上的停顿超过这个长度就算问题 (秒)
LEAD_SEC = float(os.environ.get("LEAD_SEC", "0.25"))    # 句首轻声起头超过多长算问题
LIGHT = set("呢个的吧嘛啊")                              # 轻声的语气词, 识别工具自己也常听不出来
METHOD = os.environ.get("METHOD", "rk4")
STEPS = int(os.environ.get("STEPS", "8"))
RAW_DIR = os.environ.get("SAVE_RAW", "")
ZH_PAUSE = r"[。，、；：？！]"
PUNCT = re.compile(r"[，。、；：？！,.!?;:\s“”‘’\"'()（）《》【】—…]+")


def split_sentences(text: str) -> list[str]:
    """先按句末标点切; 仍然很长的句子再在逗号处切开."""
    parts = [p.strip() for p in re.split(r"(?<=[。！？；!?;])", text) if p.strip()]
    out = []
    for p in parts:
        if len(p) <= 38:
            out.append(p)
            continue
        for q in re.split(r"(?<=[，：])", p):
            q = q.strip()
            if q:
                out.append(q if q[-1] in "，。、；：？！" else q + "，")
    return out


def text_len(t: str) -> int:
    return len(t.encode("utf-8")) + 3 * len(re.findall(ZH_PAUSE, t))


ZH_ONLY = re.compile(r"[一-鿿]+")
PYN_PUNCT = "。，、；：？！《》【】—…"
# 注音修正表: 键是分词后的词, 值是逐字注音.
# "差不多" 里的 "不" 本来读轻声, 但模型会把它读丢 (换多少 seed 都一样), 改成完整的四声.
PRON_FIX = {"差不多": ["cha4", "bu4", "duo1"]}


def to_pinyin(text: str) -> list[str]:
    """把一句台词变成模型用的注音记号, 格式与库里的 convert_char_to_pinyin 完全一致 (普通句子输出相同).

    之所以自己生成: 库对作助词的 "地" (一条一条地翻 / 早早地等) 会注成四声 di4, 这里改成轻声 de.
    """
    out: list[str] = []
    for tok in jieba.cut(text, HMM=False):
        if not ZH_ONLY.fullmatch(tok):
            for c in tok:
                if c in PYN_PUNCT or not ZH_ONLY.fullmatch(c):
                    out.append(c)
                else:
                    out += [" ", lazy_pinyin(c, style=Style.TONE3)[0]]
            continue
        if tok in PRON_FIX:
            py = PRON_FIX[tok]
        elif tok == "地":  # 单独成词的 "地" 是助词; 名词用法都在 "地方 / 山地 / 地址" 这类多字词里
            py = ["de"]
        else:
            py = lazy_pinyin(tok, style=Style.TONE3, tone_sandhi=True)
        for p in py:
            out += [" ", p]
    return out


def _snap(w: np.ndarray, pos: int, span: int) -> int:
    """在 pos 附近 ±span 个采样内找幅度最小的位置作为切点."""
    pos = max(0, min(len(w) - 1, pos))
    a, b = max(0, pos - span), min(len(w), pos + span)
    return a + int(np.argmin(np.abs(w[a:b]))) if b > a else pos


def _fade(seg: np.ndarray, n_in: int, n_out: int) -> np.ndarray:
    seg = seg.copy()
    n_in, n_out = min(n_in, len(seg) // 2), min(n_out, len(seg) // 2)
    if n_in:
        seg[:n_in] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(n_in) / n_in)
    if n_out:
        seg[-n_out:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(n_out) / n_out)
    return seg


def trim(w: np.ndarray, thr_db: float = -45.0, lead: float = 0.10, tail: float = 0.25) -> np.ndarray:
    """裁掉句首/句尾的静音, 并做淡入淡出.

    注意: 模型生成的语音常常从生成段的最开头就有声 (轻声的"那么"之类), 末尾也常常一直说到估算时长的尽头,
    所以不能按"首尾短促的声响就是杂音"去删, 那会删掉正文字音. 这里只在第一个/最后一个有声帧之外
    留一点余量, 把切点挪到幅度最低的位置, 再加淡入淡出. 否则从数字静音硬切到 -20dB 的波形, 会听到 "哒" 的一声.
    """
    fade_in, fade_out = int(SR * 0.04), int(SR * 0.06)
    win = int(SR * 0.01)
    if len(w) < 4 * win:
        return _fade(w.copy(), fade_in, fade_out)
    n = len(w) // win
    lvl = 20 * np.log10(np.sqrt(np.mean(w[: n * win].reshape(n, win) ** 2, axis=1)) + 1e-9)
    loud = np.where(lvl > thr_db)[0]
    if len(loud) == 0:
        return _fade(w.copy(), fade_in, fade_out)
    a = _snap(w, loud[0] * win - int(lead * SR), win)
    b = _snap(w, (loud[-1] + 1) * win + int(tail * SR), win)
    return _fade(w[a:b], fade_in, fade_out)


class Voice:
    def __init__(self, vdir: str, model: F5TTS):
        self.model = model
        self.ref_text = open(f"{vdir}/ref.txt", encoding="utf-8").read().strip()
        audio, sr = sf.read(f"{vdir}/ref.wav")
        assert sr == SR, f"{vdir}: 参考音频必须是 {SR}Hz"
        audio = mx.array(audio)
        rms = mx.sqrt(mx.mean(mx.square(audio)))
        if rms < TARGET_RMS:
            audio = audio * TARGET_RMS / rms
        # 语速只按真实的参考语音算
        self.ref_frames = audio.shape[0] // HOP
        self.frames_per_unit = self.ref_frames / text_len(self.ref_text)
        # 参考音频末尾补一段静音再送进模型. 参考音频紧贴着最后一个字的尾音, 模型接着往下生成时会把尾音
        # 延续成一小段杂音 (每句开口前的 "哒"); 交界处落在静音里就不会. 代价是模型会晚开口约 0.8 秒,
        # 所以估算时长时还要加上 TAIL_SEC 的余量, 多出来的开头静音由 trim 裁掉.
        if PAD_SEC > 0:
            audio = mx.concatenate([audio, mx.zeros(int(PAD_SEC * SR))])
        self.ref_len = audio.shape[0]
        self.ref_batch = mx.expand_dims(audio, axis=0)
        # 参考部分的注音仍用库的函数; 后面留一个空格记号, 再接台词的注音 (与原来整句一起转换的结果一致)
        self.ref_tokens = convert_char_to_pinyin([self.ref_text + " "])[0]

    def synth(self, s: str, seed: int) -> np.ndarray:
        dur = self.ref_len // HOP + int(self.frames_per_unit * text_len(s) * MARGIN) + int(TAIL_SEC * SR / HOP)
        wave, _ = self.model.sample(
            self.ref_batch,
            text=[self.ref_tokens + to_pinyin(s)],
            duration=dur,
            steps=STEPS,
            method=METHOD,
            speed=1.0,
            cfg_strength=2.0,
            sway_sampling_coef=-1.0,
            seed=seed,
        )
        wave = wave[self.ref_len:]
        mx.eval(wave)
        raw = np.array(wave, dtype=np.float32)
        if os.environ.get("SAVE_RAW"):
            n = len(glob.glob(os.path.join(RAW_DIR, f"{os.getpid()}_{seed}_*.raw.wav")))
            sf.write(os.path.join(RAW_DIR, f"{os.getpid()}_{seed}_{n}.raw.wav"), raw, SR)
        return trim(raw)


def asr_words(w: np.ndarray) -> list[dict]:
    """回识别, 返回带时间戳的字."""
    x16 = np.interp(np.arange(int(len(w) * 16000 / SR)) * SR / 16000, np.arange(len(w)), w).astype(np.float32)
    r = mlx_whisper.transcribe(x16, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="zh",
                               initial_prompt="以下是普通话的简体中文句子。", word_timestamps=True)
    return [wd for seg in r["segments"] for wd in seg.get("words", [])]


def _num_to_zh(s: str) -> str:
    """把不超过四位数的阿拉伯数字写成汉字 (识别工具会把 "五百" 写成 "500")."""
    n = int(s)
    if n >= 10000:
        return s
    d, out, units, zero = "零一二三四五六七八九", "", ["", "十", "百", "千"], False
    for p in range(3, -1, -1):
        v = n // (10 ** p) % 10
        if v == 0:
            zero = bool(out)
            continue
        if zero:
            out += "零"
        if not (p == 1 and v == 1 and not out):   # 十四 不写成 一十四
            out += d[v]
        out += units[p]
        zero = False
    return out or "零"


# 比对时视为等价的写法: 的/地/得, 他/她/它, 以及识别工具偶尔输出的繁体字
EQUIV = str.maketrans({"地": "的", "得": "的", "它": "他", "她": "他", "這": "这", "還": "还", "證": "证", "們": "们",
                       "說": "说", "車": "车", "個": "个", "時": "时", "間": "间", "為": "为", "來": "来", "麼": "么",
                       "對": "对", "過": "过", "學": "学", "開": "开", "現": "现", "發": "发", "經": "经"})


def norm_cmp(t: str) -> str:
    """用于逐字比对的归一化: 去掉标点, 数字写成汉字, 等价字统一, 去掉其他符号."""
    t = re.sub(r"[0-9]+", lambda m: _num_to_zh(m.group()), re.sub(r"3[dD]", "山地", t))
    return re.sub(r"[^一-鿿]", "", t.translate(EQUIV))


def same_sound(x: str, y: str) -> bool:
    """读音相同 (不看声调): 用来区分 "识别工具选了同音字" 和 "模型读错 / 漏读"."""
    return len(x) == len(y) and all(lazy_pinyin(a, style=Style.NORMAL) == lazy_pinyin(b, style=Style.NORMAL)
                                    for a, b in zip(x, y))


def _gaps(w: np.ndarray, min_ms: float) -> list[tuple[float, float]]:
    """波形里的静音间隔 (秒): 以 10ms 为一帧, 电平比全句高电平低 32dB 以上、持续不短于 min_ms 的段."""
    win = int(SR * 0.01)
    n = len(w) // win
    if n < 30:
        return []
    lvl = 20 * np.log10(np.sqrt(np.mean(w[: n * win].reshape(n, win) ** 2, axis=1)) + 1e-9)
    quiet = lvl < np.percentile(lvl, 95) - 32
    out, i, total = [], 0, len(w) / SR
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            g0, g1 = i * 0.01, j * 0.01
            if (g1 - g0) * 1000 >= min_ms and g0 > 0.25 and g1 < total - 0.15:   # 开头 0.25s 内的是起句前的静音
                out.append((g0, g1))
            i = j
        else:
            i += 1
    return out


def check(script: str, w: np.ndarray):
    """质检一句合成结果. 返回 missing (漏读的字), extra (多读的字), bad (不在标点位置上的停顿), heard (识别文本)."""
    ws = asr_words(w)
    raw = [wd["word"] for wd in ws]
    heard = "".join(raw)
    a, b = norm_cmp(script), norm_cmp(heard)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    missing, extra, h2s = "", "", {}
    deleted, replaced = "", ""   # 单纯少读的字 / 被识别成别的字的字
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal" or (tag == "replace" and same_sound(a[i1:i2], b[j1:j2])):
            for k in range(i2 - i1):
                h2s[j1 + k] = i1 + k
        elif tag == "delete":
            missing += a[i1:i2]
            deleted += a[i1:i2]
        elif tag == "insert":
            extra += b[j1:j2]
        else:
            missing += a[i1:i2]
            extra += b[j1:j2]
            replaced += a[i1:i2]

    # 每个字前面是不是标点 (允许停顿的位置)
    s2 = re.sub(r"[0-9]+", lambda m: _num_to_zh(m.group()), script)
    # 标点后面如果紧跟的是轻声语气词 ("呢，"), 语气词常常听不出来, 那么语气词后面的字仍算在标点位置上
    before_punct, j, prev = [False] * len(a), -1, True
    for c in s2:
        if ZH_ONLY.fullmatch(c) or c.isdigit():
            j += 1
            if j < len(before_punct):
                before_punct[j] = prev
            prev = prev and c in LIGHT
        else:
            prev = True

    # 合理的停顿只有一个条件: 时间上与原文的标点位置对得上 (识别出的第 k 个字之前在原文里是标点,
    # 且这个字的起始时间落在停顿附近). 识别工具给出的字的时间常常是平滑过的, 会把停顿算进相邻字的时长里
    # (例如 "奖 学金": "学" 被标成 0.7 秒), 所以不能靠 "停顿落在哪两个字之间" 来判断 —— 那样词内停顿
    # 会因为定位不到而被放过. 对不上标点位置的停顿, 不论能否定位, 一律算词内停顿.
    idx = [len(norm_cmp("".join(raw[:k]))) for k in range(len(ws) + 1)]
    allowed = []
    for k in range(1, len(ws)):
        si = h2s.get(idx[k])
        if si is None:
            continue
        if before_punct[si] or (si <= 4 and any(a[:si].endswith(w) for w in OK_PAUSE_AFTER)):
            allowed.append(ws[k]["start"])
    bad = []
    # 每个字属于哪个词 (按分词结果), 用来判断停顿是否落在词的内部
    wid, k2 = [], 0
    for tok in jieba.cut(re.sub(r"[^\u4e00-\u9fff0-9]", "", s2), HMM=False):
        wid += [k2] * len(tok)
        k2 += 1

    def around(g0, g1):
        """停顿两侧各是哪个字: 把停顿前后的音频分别拿去识别 (整句识别给出的字的时间是平滑过的, 定位不准)."""
        try:
            left = norm_cmp("".join(x["word"] for x in asr_words(w[: int(g0 * SR)])))
            right = norm_cmp("".join(x["word"] for x in asr_words(w[int(g1 * SR):])))
        except Exception:
            return None
        eq = lambda x: [i1 + k for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, a, x, autojunk=False).get_opcodes()
                        if tag == "equal" for k in range(i2 - i1)]
        li = eq(left)
        ri = [i for i in eq(right) if not li or i > max(li)]
        return (max(li), min(ri)) if li and ri else None

    for g0, g1 in _gaps(w, PAUSE_MS):
        # 容差要收紧: 识别工具会把停顿算进前一个字的时长, 使标点后那个字的起始时间比停顿结束晚一些;
        # 容差放到 0.35s 时, "奖 学金" 这种停顿会被误当成逗号位置的停顿.
        if any(g0 - 0.10 <= t <= g1 + 0.12 for t in allowed):
            continue
        pair = around(g0, g1)
        same_word = (pair is not None and len(wid) == len(a) and max(pair) < len(wid)
                     and wid[pair[0]] == wid[pair[1]])
        # 不在标点位置上的停顿, 只有两种情况算问题: 落在词的内部 (奖|学金), 或者太长 (词组之间停顿过久).
        # 词与词之间一两百毫秒的短停顿是正常的语气起伏, 不算问题 —— 否则没有标点的长句怎么生成都不会合格.
        if g1 - g0 < FREE_PAUSE_SEC and not same_word:
            continue
        label = f"{a[pair[0]]}|{a[pair[1]]}" if pair and max(pair) < len(a) else f"?@{g0:.1f}s"
        bad.append(f"{label}={(g1 - g0) * 1000:.0f}ms")

    # 句首轻声起头: 模型有时会在句子最开头多生成一个很轻的字 (听感是 "他 他天天"), 识别工具会把它和后面的同一个字
    # 合并, 所以逐字比对发现不了. 这里看波形: 从第一次出现可闻声音到进入正常音量, 如果隔了 LEAD_SEC (默认 0.25s) 以上, 就算有问题.
    win = int(SR * 0.01)
    n = min(len(w) // win, 60)   # 只看开头 0.6s
    lvl = 20 * np.log10(np.sqrt(np.mean(w[: n * win].reshape(n, win) ** 2, axis=1)) + 1e-9)
    audible = np.where(lvl > -58)[0]
    loud = np.where(lvl > -30)[0]
    if len(audible) and len(loud) and (loud[0] - audible[0]) * 0.01 > LEAD_SEC:
        bad.append(f"句首轻声起头{(loud[0] - audible[0]) * 0.01:.2f}s@{audible[0] * 0.01:.1f}s")
    return {"missing": missing, "extra": extra, "deleted": deleted, "replaced": replaced, "bad": bad, "heard": heard}


MAX_ASR_VARIANT = 3   # 识别工具把字听成别的字 (山地车 -> 三D车, 上去 -> 算去) 最多容忍几个


def grade(c: dict) -> tuple:
    """越小越好: (单纯少读的实词字数, 词内停顿数, 被识别成别的字的实词字数, 缺字和多读的总数). 全零就是完美."""
    nl = lambda t: [ch for ch in t if ch not in LIGHT]
    return (len(nl(c.get("deleted", ""))), len(c["bad"]), len(nl(c.get("replaced", ""))),
            len(c["missing"]) + len(c["extra"]))


def passed(c: dict) -> bool:
    """合格: 没有单纯少读实词 (例如吞掉 "不"), 没有词内停顿, 识别工具听成别的字的字不超过 MAX_ASR_VARIANT."""
    g = grade(c)
    return g[0] == 0 and g[1] == 0 and g[2] <= MAX_ASR_VARIANT


def next_seeds(done: int, n: int) -> list[int]:
    """从第 done 次尝试起的 n 个 seed. 前几次用 SEEDS, 用完之后按次数派生, 保证重跑时不合格的句子每次都换新的 seed."""
    return [SEEDS[i] if i < len(SEEDS) else 1000 + 7 * (i - len(SEEDS)) for i in range(done, done + n)]


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    src, out = sys.argv[1], sys.argv[2]
    report_path = sys.argv[3] if len(sys.argv) > 3 else out + ".report.txt"
    voices_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "voices")
    parts_dir = out + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    manifest_path = os.path.join(parts_dir, "manifest.json")
    manifest = json.load(open(manifest_path, encoding="utf-8")) if os.path.exists(manifest_path) else {}

    lines = []
    for raw in open(src, encoding="utf-8"):
        m = re.match(r"^\s*([A-Za-z_][\w-]*)\s*[：:]\s*(.+?)\s*$", raw)
        if m:
            lines.append((m.group(1), m.group(2)))
    cues = []  # (speaker, sentence)
    for spk, text in lines:
        for s in split_sentences(text):
            cues.append((spk, s))
    if not cues:
        sys.exit("文稿里没有找到台词行")

    t0 = time.time()
    model = F5TTS.from_pretrained("lucasnewman/f5-tts-mlx")
    print(f"模型加载 {time.time() - t0:.1f}s; 共 {len(cues)} 句, {len(lines)} 段台词", flush=True)
    voices = {}

    pieces, report = [], []
    for i, (spk, s) in enumerate(cues, 1):
        if spk not in voices:
            voices[spk] = Voice(os.path.join(voices_dir, spk), model)
        # 缓存文件按 "音色 + 台词内容" 命名: 改稿后句子序号会变, 按序号命名会取到别的句子的音频
        key = f"{spk}_{hashlib.sha1(s.encode('utf-8')).hexdigest()[:10]}"
        wav_path = os.path.join(parts_dir, key + ".wav")
        best = manifest.get(s)
        if best and best.get("ok") and os.path.exists(wav_path):
            # 复用之前一定用当前的质检规则重新检查一遍: 规则改严之后, 旧缓存里 "合格" 的结论可能已经不成立
            w = np.array(sf.read(wav_path, dtype="float32")[0])
            if not RECHECK:
                # 不复核: 沿用缓存清单里记下的质检结果
                report.append(dict(i=i, spk=spk, s=s, c=best, seed=best["seed"], tries=0))
                print(f"[{i}/{len(cues)}] 复用  {s}", flush=True)
            else:
                c = check(s, w)
                if passed(c):
                    report.append(dict(i=i, spk=spk, s=s, c=c, seed=best["seed"], tries=0))
                    print(f"[{i}/{len(cues)}] 复用 (重新检查通过)  {s}", flush=True)
                else:
                    print(f"[{i}/{len(cues)}] 缓存按当前规则不合格, 重新合成 | 词内停顿: {' '.join(c['bad']) or '无'} | {s}", flush=True)
                    best = None
        # 不重试不合格的句子: 上次合成的那一段音频还在, 就直接沿用
        keep = best is not None and not best.get("ok") and not RETRY_FAILED and os.path.exists(wav_path)
        if keep:
            w = np.array(sf.read(wav_path, dtype="float32")[0])
            report.append(dict(i=i, spk=spk, s=s, c=best, seed=best["seed"], tries=0))
            print(f"[{i}/{len(cues)}] 沿用上次结果 (不合格, 未重试)  {s}", flush=True)
        if best is None or (not best.get("ok") and not keep):
            # 之前 (含上一次运行) 已经试过的次数: 旧版本的清单里没有记, 不合格的旧条目都是试满了 SEEDS 的
            done = best.get("tries", len(SEEDS)) if best else 0
            best, w, n_ok, tries = None, None, 0, 0
            for seed in next_seeds(done, MAX_TRIES):
                tries += 1
                ts = time.time()
                cand = voices[spk].synth(s, seed)
                c = check(s, cand)
                g = grade(c)
                n_ok += int(passed(c))
                flag = "完美" if g == (0, 0, 0, 0) else ("合格" if passed(c) else "不合格")
                print(f"[{i}/{len(cues)}] seed={seed} {flag} {len(cand)/SR:.1f}s/{time.time()-ts:.0f}s | {s}"
                      f" | 缺字: {c['missing'] or '无'} | 多读: {c['extra'] or '无'} | 停顿/起头问题: {' '.join(c['bad']) or '无'}"
                      f" | 听到: {c['heard']}", flush=True)
                # 合格的优先; 都合格或都不合格时, 四项得分越小越好
                if best is None or (not passed(c), g) < (not passed(best), grade(best)):
                    best = dict(c, seed=seed)
                    w = cand
                    sf.write(wav_path, cand, SR)
                if g == (0, 0, 0, 0) or (passed(c) and n_ok >= PERFECT_TRIES):
                    break
            best["tries"] = done + tries
            best["ok"] = passed(best)
            manifest[s] = best
            json.dump(manifest, open(manifest_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            report.append(dict(i=i, spk=spk, s=s, c=best, seed=best["seed"], tries=tries))

        prev_spk = report[-2]["spk"] if len(report) > 1 else None
        gap = TURN_GAP_SEC if prev_spk is not None and prev_spk != spk else GAP_SEC
        if pieces:
            pieces.append(np.zeros(int(gap * SR), dtype=np.float32))
        pieces.append(w)

    result = np.concatenate(pieces)
    sf.write(out, result, SR)
    bad = [r for r in report if not passed(r["c"])]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"文稿: {src}\n输出: {out}  ({len(result)/SR:.1f}s)\n方法: {METHOD} x{STEPS}\n")
        f.write(f"共 {len(report)} 句, 不合格 {len(bad)} 句\n")
        f.write("判定: 逐字比对回识别结果. 没有单纯少读实词、没有词内停顿 (>=130ms 且不在标点位置)、没有句首轻声起头、"
                f"识别工具听成别的字的字不超过 {MAX_ASR_VARIANT} 个, 才算合格; 四项全零为完美.\n\n")
        for r in report:
            c = r["c"]
            state = "完美" if grade(c) == (0, 0, 0, 0) else ("合格" if passed(c) else "不合格")
            f.write(f"[{r['i']:02d}] {r['spk']} {state}  seed={r['seed']}  试了 {r['tries']} 次\n  原文: {r['s']}\n"
                    f"  识别: {c['heard']}\n  缺字: {c['missing'] or '无'}   多读: {c['extra'] or '无'}   "
                    f"停顿/起头问题: {' '.join(c['bad']) or '无'}\n")
    print(f"完成: {out} ({len(result)/SR:.1f}s, {len(report)} 句, 不合格 {len(bad)} 句, 用时 {time.time()-t0:.0f}s)")
    for r in bad:
        print(f"  不合格 [{r['i']:02d}] {r['s']} | 缺字: {r['c']['missing'] or '无'} | 多读: {r['c']['extra'] or '无'} | "
              f"停顿/起头问题: {' '.join(r['c']['bad']) or '无'} | 识别: {r['c']['heard']}")


if __name__ == "__main__":
    main()
