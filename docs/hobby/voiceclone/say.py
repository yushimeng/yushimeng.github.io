"""固定音色合成: 模型只加载一次, 按句循环 sample, 拼接输出.
用法: python say.py <voice_dir> <text|-> <out.wav> [seed] [speed]
  text 为 "-" 时从 stdin 读取.
"""
import os
import re
import sys
import time

import mlx.core as mx
import numpy as np
import soundfile as sf

from f5_tts_mlx.cfm import F5TTS
from f5_tts_mlx.utils import convert_char_to_pinyin

SR = 24_000
HOP = 256
TARGET_RMS = 0.1
GAP_SEC = 0.25
ZH_PAUSE = r"[。，、；：？！]"
# 采样: rk4 最慢最稳; midpoint 约快 2 倍; euler 8 步约快 4 倍 (M2 实测, 质量需试听)
METHOD = os.environ.get("METHOD", "rk4")
STEPS = int(os.environ.get("STEPS", "8"))


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？；!?;.\n])", text)
    return [p.strip() for p in parts if p.strip()]


def text_len(t: str) -> int:
    return len(t.encode("utf-8")) + 3 * len(re.findall(ZH_PAUSE, t))


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    vdir, text, out = sys.argv[1], sys.argv[2], sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
    speed = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    if text == "-":
        text = sys.stdin.read()

    ref_text = open(f"{vdir}/ref.txt", encoding="utf-8").read().strip()
    audio, sr = sf.read(f"{vdir}/ref.wav")
    assert sr == SR, f"参考音频必须是 {SR}Hz"
    audio = mx.array(audio)
    rms = mx.sqrt(mx.mean(mx.square(audio)))
    if rms < TARGET_RMS:
        audio = audio * TARGET_RMS / rms
    ref_frames = audio.shape[0] // HOP
    ref_batch = mx.expand_dims(audio, axis=0)

    t0 = time.time()
    model = F5TTS.from_pretrained("lucasnewman/f5-tts-mlx")
    print(f"模型加载 {time.time() - t0:.1f}s", flush=True)

    sents = split_sentences(text)
    gap = np.zeros(int(GAP_SEC * SR), dtype=np.float32)
    pieces = []
    t1 = time.time()
    for i, s in enumerate(sents, 1):
        ts = time.time()
        # 每句单独估算时长 (原库多句模式用整段文本估算, 会偏长)
        dur = ref_frames + int(ref_frames / text_len(ref_text) * text_len(s) / speed)
        wave, _ = model.sample(
            ref_batch,
            text=convert_char_to_pinyin([ref_text + " " + s]),
            duration=dur,
            steps=STEPS,
            method=METHOD,
            speed=speed,
            cfg_strength=2.0,
            sway_sampling_coef=-1.0,
            seed=seed,
        )
        wave = wave[audio.shape[0]:]
        mx.eval(wave)
        w = np.array(wave, dtype=np.float32)
        if pieces:
            pieces.append(gap)
        pieces.append(w)
        print(f"[{i}/{len(sents)}] {len(w) / SR:.2f}s 用时 {time.time() - ts:.1f}s  {s}", flush=True)

    result = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    sf.write(out, result, SR)
    print(f"输出: {out} ({len(result) / SR:.2f}s, {len(sents)} 句, seed={seed}, 合成 {time.time() - t1:.1f}s)")


if __name__ == "__main__":
    main()
