#!/usr/bin/env bash
set -uo pipefail
PROJ=<PROJECT_ROOT>
cd "$PROJ" || exit 99
export HOME="$PROJ/.home"
export XDG_CACHE_HOME="$PROJ/.cache"
export UV_CACHE_DIR="$PROJ/.uv-cache"
export UV_TOOL_DIR="$PROJ/.uv-tools"
export UV_PYTHON_INSTALL_DIR="$PROJ/.uv-python"
export PATH="$PROJ/.uv-bin:$PATH"
mkdir -p artifacts/followup
cmd="$*"
out="artifacts/followup/.last_stdout"
err="artifacts/followup/.last_stderr"
: > "$out"
: > "$err"
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
bash -lc "$cmd" >"$out" 2>"$err"
rc=$?
python3 - "$start" "$cmd" "$rc" "$out" "$err" <<PY
import json, sys
from pathlib import Path
start, cmd, rc, outp, errp = sys.argv[1:]
def tail(path, n=5000):
    text = Path(path).read_text(errors="replace")
    return text[-n:]
rec = {"time": start, "cmd": cmd, "returncode": int(rc), "stdout_tail": tail(outp), "stderr_tail": tail(errp)}
with Path("artifacts/followup/command_log.jsonl").open("a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
PY
cat "$out"
cat "$err" >&2
exit "$rc"
