#!/bin/bash
# 固定音色的声音克隆
#   注册音色: voice.sh add  <名字> <参考音频(任意格式, 8~12秒)> "<参考音频里说的原话>"
#   合成:     voice.sh say  <名字> "<要读的文字>" [输出.wav] [seed]
#   列出音色: voice.sh list
#   长文本:   cat 稿子.txt | voice.sh say <名字> - out.wav     (语速 SPEED=0.9; 提速 METHOD=euler 或 METHOD=midpoint)
# 模型只加载一次; 长文本按 。！？；!?; 和换行切句, 每句用同一份参考+同一 seed 合成后拼接
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
VOICES="$DIR/voices"
mkdir -p "$VOICES"

case "${1:-}" in
add)
  [ $# -lt 4 ] && { echo "用法: $0 add <名字> <参考音频> \"<原话>\""; exit 1; }
  V="$VOICES/$2"; mkdir -p "$V"
  # 24k 单声道 + 去首尾静音
  ffmpeg -y -loglevel error -i "$3" -ac 1 -ar 24000 \
    -af "silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse" \
    "$V/ref.wav"
  printf '%s' "$4" > "$V/ref.txt"
  echo "已注册音色 [$2]，参考时长 $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$V/ref.wav") 秒"
  ;;
say)
  [ $# -lt 3 ] && { echo "用法: $0 say <名字> \"<文字>\" [out.wav] [seed]"; exit 1; }
  V="$VOICES/$2"; [ -f "$V/ref.wav" ] || { echo "音色 [$2] 不存在，先 add"; exit 1; }
  OUT="${4:-$2_$(date +%H%M%S).wav}"; SEED="${5:-42}"
  # 模型只加载一次, 按句合成并拼接 (见 say.py); 文字传 "-" 则从 stdin 读
  "$DIR/bin/python" "$DIR/say.py" "$V" "$3" "$OUT" "$SEED" "${SPEED:-1.0}"
  ;;
list)
  for v in "$VOICES"/*/; do [ -d "$v" ] && echo "$(basename "$v"): $(cat "$v/ref.txt")"; done
  ;;
*)
  sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
