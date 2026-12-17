#!/bin/bash
# レポートの Markdown を PDF にする。ホストで実行する (uvx と Google Chrome を使う)。
#   docs/report/tools/build_pdf.sh <レポートの .md> [出力の .pdf]
# 出力を省くと、.md と同じ場所に同じ名前の .pdf を作る。図は .md からの相対パスで読む。
# 図を作るスクリプト (各レポートの assets/) は、先に実行しておく。
set -euo pipefail
[ $# -ge 1 ] && [ -f "$1" ] || { echo "使い方: $0 <レポートの .md> [出力の .pdf]" >&2; exit 1; }
md=$(realpath "$1")
pdf=$(realpath -m "${2:-${md%.md}.pdf}")
dir=$(dirname "$md")
title=$(sed -n 's/^# //p' "$md" | head -1)
html=$(mktemp -p "$dir" .build_pdf.XXXXXX.html)  # 図の相対パスが解決できるよう、.md と同じ場所に置く
trap 'rm -f "$html"' EXIT
body=$(uvx --quiet --from markdown==3.7 markdown_py -x tables -x fenced_code -x sane_lists "$md")
cat > "$html" <<EOF
<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><title>$title</title>
<style>
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Noto Sans CJK JP", sans-serif; font-size: 10pt; line-height: 1.65; color: #0b0b0b; }
h1 { font-size: 17pt; border-bottom: 2px solid #2a78d6; padding-bottom: 4px; }
h2 { font-size: 13pt; margin-top: 1.4em; border-left: 4px solid #2a78d6; padding-left: 8px; break-after: avoid; }
h3 { font-size: 11pt; margin-top: 1.1em; break-after: avoid; }
table { border-collapse: collapse; margin: 0.6em 0; font-size: 9pt; break-inside: avoid; }
th, td { border: 1px solid #c3c2b7; padding: 3px 7px; vertical-align: top; }
th { background: #f0efec; }
code { font-family: "Noto Sans Mono CJK JP", monospace; font-size: 0.9em; background: #f3f3f0; padding: 0 3px; }
pre { background: #f3f3f0; padding: 8px; font-size: 8.5pt; break-inside: avoid; }
img { max-width: 100%; display: block; margin: 0.5em auto; }
p:has(> img) { break-inside: avoid; break-after: avoid; }
p:has(> em:only-child) { text-align: center; font-size: 8.5pt; color: #52514e; margin-top: 0; }
</style></head><body>
$body
</body></html>
EOF
google-chrome --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$pdf" "file://$html" 2>/dev/null
echo "-> $pdf"
