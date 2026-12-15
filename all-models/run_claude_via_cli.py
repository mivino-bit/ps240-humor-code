"""Ask Claude Opus 5.5 to rate every test image the same way the GPT models were asked.

Same instruction, one image per call, no examples, and the very same prepared image files as the
GPT second runs (RGB, at most 1024 pixels, JPEG quality 90, made by run_gpt_via_codex.py). Each
call goes through the Claude Code command line tool with its default system prompt replaced by an
empty one, no tools and no connectors. Like the Codex tool used for the GPT second runs, the tool
still adds some text of its own before the image: a one-line identity statement, account and computer
details, and the signed-in user's general preferences file (CLAUDE.md). None of it
is about images or humor. The rating is the first number in the reply; a reply whose first number is
not between 1 and 10 is asked again, up to three tries.

Adding "safe" as a last argument repeats the run with Claude Code's --safe-mode, which turns the
preferences file and other local settings off; that repeat is saved under its own name (..._safemode).

Run from the PS240 folder, after signing in to the command line tool once (claude, then /login):
  humor-interim/.venv/bin/python humor-interim/all-models/run_claude_via_cli.py test
  humor-interim/.venv/bin/python humor-interim/all-models/run_claude_via_cli.py fade
  humor-interim/.venv/bin/python humor-interim/all-models/run_claude_via_cli.py test 8 safe
It can be stopped and started again: finished images are kept.
"""
import base64
import concurrent.futures as futures
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLAUDE = str(Path.home() / ".local/bin/claude")
MODEL, EFFORT = "claude-opus-5-5", "medium"
PROMPT = ("You will see an image. Rate how funny a typical person would find this image on a scale from 1 to 10, where 1 means "
          "'not funny at all' and 10 means 'extremely funny'. Decimal values are allowed. Respond with only the number and nothing else.")
what = sys.argv[1]
workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
safe = len(sys.argv) > 3 and sys.argv[3] == "safe"
tag = f"anthropic_{MODEL}_effort-{EFFORT}_zeroshot_cli" + ("_safemode" if safe else "")
images = HERE / "codex-work" / f"openai_gpt-6.2-sol_effort-medium_zeroshot_codex_{what}" / "images"   # the GPT runs' own files
work = HERE / "claude-cli-work" / f"{tag}_{what}"
work.mkdir(parents=True, exist_ok=True)
log = work / "answers.jsonl"
lock = threading.Lock()

jobs = {p.stem: p for p in images.glob("*.jpg")}
done = {}
if log.exists():
    for line in log.read_text().splitlines():
        row = json.loads(line)
        if row["rating"] is not None:
            done[row["name"]] = row
todo = sorted((n for n in jobs if n not in done), key=lambda n: (len(n), n))
print(f"{tag} {what}: {len(jobs)} images, {len(done)} done, {len(todo)} to go, {workers} at a time", flush=True)


def ask(name):
    data = base64.b64encode(jobs[name].read_bytes()).decode()
    message = {"type": "user", "message": {"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
        {"type": "text", "text": PROMPT}]}}
    command = [CLAUDE, "-p", "--model", MODEL, "--effort", EFFORT, "--system-prompt", "", "--tools", "", "--strict-mcp-config", "--no-session-persistence",
               "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"] + (["--safe-mode"] if safe else [])
    rating, answer, model_used, tokens = None, "", None, None
    for attempt in range(3):
        try:
            out = subprocess.run(command, input=json.dumps(message) + "\n", capture_output=True, text=True, timeout=150, cwd=work)
        except subprocess.TimeoutExpired:
            continue
        for line in out.stdout.splitlines():
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if o.get("type") == "assistant":
                model_used = o["message"].get("model")
            if o.get("type") == "result":
                answer = str(o.get("result") or "")
                tokens = (o.get("usage") or {}).get("output_tokens")
        m = re.search(r"\d+(?:\.\d+)?", answer)
        if m and 1 <= float(m.group()) <= 10 and model_used == MODEL:
            rating = float(m.group())
            break
    row = {"name": name, "rating": rating, "answer": answer[:2000], "model": model_used, "output_tokens": tokens}   # the main run of Dec 14 kept only 200 characters
    with lock:
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
    return row


with futures.ThreadPoolExecutor(workers) as pool:
    for k, row in enumerate(pool.map(ask, todo), 1):
        if k % 25 == 0 or row["rating"] is None:
            print(f"  {k}/{len(todo)}  {row['name']}: {row['rating']}  ({row['answer'][:40]!r})", flush=True)

rows = {}
for line in log.read_text().splitlines():
    row = json.loads(line)
    if row["rating"] is not None:
        rows[row["name"]] = row
missing = [n for n in jobs if n not in rows]
print(f"rated {len(rows)} of {len(jobs)}; missing: {missing[:10]}", flush=True)
if what == "test" and not missing:
    human = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["range_ratings_mean"])["range_ratings_mean"].to_pylist()
    out = pd.DataFrame({"index": range(len(human)), "human_rating": human, "predicted_rating": [rows[str(i)]["rating"] for i in range(len(human))]})
    (HERE / "predictions").mkdir(exist_ok=True)
    out.to_csv(HERE / "predictions" / f"{tag}_test.csv", index=False)
    print("wrote", HERE / "predictions" / f"{tag}_test.csv")
if what == "fade" and not missing:
    out = pd.DataFrame([{"original": n.rsplit("_", 1)[0] + ".jpg", "percent_faded_in": int(n.rsplit("_", 1)[1]), "rating": rows[n]["rating"]} for n in sorted(rows)])
    out.to_csv(HERE / "predictions" / f"{tag}_fade.csv", index=False)
    print("wrote", HERE / "predictions" / f"{tag}_fade.csv")
