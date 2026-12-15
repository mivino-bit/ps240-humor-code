"""Ask a GPT model to rate every test image, through the Codex command line tool.

Dan's rating for each image from his Sol and Terra runs never reached this Mac (only his summary
numbers did), and the follow-up tests need a rating for every image. This repeats his run with
the same prompt and the same image preparation (RGB, at most 1024 pixels, JPEG quality 90),
signed in to a Codex account instead of an API key. It is a second run of the same
models, so its numbers are close to Dan's but not identical.

Run from the PS240 folder:
  humor-interim/.venv/bin/python humor-interim/all-models/run_gpt_via_codex.py gpt-6.2-sol medium test
  humor-interim/.venv/bin/python humor-interim/all-models/run_gpt_via_codex.py gpt-6.2-sol medium fade
It can be stopped and started again: finished images are kept.
"""
import concurrent.futures as futures
import io
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
PROMPT = ("You will see an image. Rate how funny a typical person would find this image on a scale from 1 to 10, where 1 means "
          "'not funny at all' and 10 means 'extremely funny'. Decimal values are allowed. Respond with only the number and nothing else.")
model, effort, what = sys.argv[1], sys.argv[2], sys.argv[3]
workers = int(sys.argv[4]) if len(sys.argv) > 4 else 6
tag = f"openai_{model}_effort-{effort}_zeroshot_codex"
work = HERE / "codex-work" / f"{tag}_{what}"
(work / "images").mkdir(parents=True, exist_ok=True)
log = work / "answers.jsonl"
lock = threading.Lock()

table = pq.read_table(ROOT / "pairs/sources/test.parquet", columns=["image", "range_ratings_mean"])
images, human = table["image"], np.asarray(table["range_ratings_mean"].to_pylist(), float)
open_image = lambda i: Image.open(io.BytesIO(images[int(i)].as_py()["bytes"])).convert("RGB")


def prepare(img, name):
    path = work / "images" / f"{name}.jpg"
    if not path.exists():
        img = img.copy()
        img.thumbnail((1024, 1024))
        img.save(path, "JPEG", quality=90)
    return path


jobs = {}                                            # name -> image file
if what == "test":
    for i in range(len(human)):
        jobs[str(i)] = prepare(open_image(i), str(i))
else:                                                # the six pairs Claude also rated, faded in 10% steps
    pairs = pd.read_csv(ROOT / "pairs/test_pairs.csv").set_index("original_filename")
    for original in pd.read_csv(ROOT / "claude-ratings/claude_fade_in.csv").original.unique():
        a, b = np.asarray(open_image(pairs.edited_index[original]), float), np.asarray(open_image(pairs.original_index[original]), float)
        for percent in range(0, 101, 10):
            name = f"{original[:-4]}_{percent:03d}"
            jobs[name] = prepare(Image.fromarray(((1 - percent / 100) * a + percent / 100 * b).round().astype(np.uint8)), name)

done = {}
if log.exists():
    for line in log.read_text().splitlines():
        row = json.loads(line)
        if row["rating"] is not None:
            done[row["name"]] = row
todo = [n for n in jobs if n not in done]
print(f"{tag} {what}: {len(done)} done, {len(todo)} to go, {workers} at a time", flush=True)


def ask(name):
    command = [CODEX, "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-m", model, "-c", f'model_reasoning_effort="{effort}"',
               "-C", str(work / "images"), "-i", str(jobs[name]), "-"]
    rating, tokens, answer = None, None, ""
    for attempt in range(3):
        try:
            r = subprocess.run(command, input=PROMPT, capture_output=True, text=True, timeout=150)
        except subprocess.TimeoutExpired:
            continue
        answer = r.stdout.strip()
        found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", answer.splitlines()[-1] if answer else "")
        used = re.search(r"tokens used\s*\n\s*([\d,]+)", r.stderr)
        tokens = int(used.group(1).replace(",", "")) if used else None
        if found and 1 <= float(found.group(1)) <= 10:
            rating = float(found.group(1))
            break
    row = {"name": name, "rating": rating, "tokens": tokens, "answer": answer[-80:]}
    with lock:
        with open(log, "a") as f:
            f.write(json.dumps(row) + "\n")
        if rating is not None:
            done[name] = row
        if len(done) % 50 == 0:
            print(f"  {len(done)} of {len(jobs)}", flush=True)


with futures.ThreadPoolExecutor(workers) as pool:
    list(pool.map(ask, todo))

missing = [n for n in jobs if n not in done]
tokens = sum(r["tokens"] or 0 for r in done.values())
print(f"finished: {len(done)} of {len(jobs)} rated, {len(missing)} missing, about {tokens / 1e6:.1f} million tokens", flush=True)
if what == "test" and not missing:
    pred = np.array([done[str(i)]["rating"] for i in range(len(human))])
    pd.DataFrame({"index": np.arange(len(human)), "human_rating": human, "predicted_rating": pred}).to_csv(HERE / "predictions" / f"{tag}_test.csv", index=False)
    r = float(np.corrcoef(pred, human)[0, 1])
    print(f"saved predictions/{tag}_test.csv | MAE {np.mean(np.abs(pred - human)):.3f} RMSE {np.sqrt(np.mean((pred - human) ** 2)):.3f} r {r:.3f}", flush=True)
if what == "fade" and not missing:
    rows = [{"original": n.rsplit("_", 1)[0] + ".jpg", "percent_faded_in": int(n.rsplit("_", 1)[1]), "rating": done[n]["rating"]} for n in jobs]
    pd.DataFrame(rows).to_csv(HERE / f"fade_{tag}.csv", index=False)
    print(f"saved fade_{tag}.csv", flush=True)
