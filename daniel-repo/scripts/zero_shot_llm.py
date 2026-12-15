"""Extension: ask a frontier multimodal model to rate each image's funniness zero-shot.

No task-specific training: each image is sent with the same prompt and the numeric
answer is parsed. Results are appended row-by-row, so an interrupted run resumes
where it stopped. Output goes to outputs/predictions/<provider>_<model>_zeroshot_<split>.csv,
which scripts/evaluate.py picks up automatically for the test split.

API keys are read from OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY.

Usage:
    python -m scripts.zero_shot_llm --provider openai --model gpt-6.1-terra --reasoning-effort none --limit 20
    python -m scripts.zero_shot_llm --provider openai --model gpt-6.1-terra --reasoning-effort none
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import os
import re
import threading
import time

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import PREDICTIONS_DIR, PROJECT_ROOT, RATING_MAX, RATING_MIN, SPLITS, TARGET_COLUMN
from src.data import load_split

REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

PROMPT = (
    "You will see an image. Rate how funny a typical person would find this image "
    f"on a scale from {RATING_MIN:g} to {RATING_MAX:g}, where {RATING_MIN:g} means "
    f"'not funny at all' and {RATING_MAX:g} means 'extremely funny'. "
    "Decimal values are allowed. Respond with only the number and nothing else."
)


def load_dotenv() -> None:
    """Load KEY=VALUE lines from ps240-project/.env into os.environ (without overwriting)."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


def to_jpeg_bytes(image: Image.Image, max_side: int = 1024) -> bytes:
    image = image.convert("RGB")
    image.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def make_client(provider: str, model: str, reasoning_effort: str | None = None):
    """Return a function that maps JPEG bytes to (raw_text, usage_dict)."""
    if provider == "openai":
        from openai import OpenAI

        client = OpenAI()

        def ask(jpeg: bytes) -> tuple[str, dict]:
            url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
            kwargs = {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    }
                ],
            }
            if reasoning_effort is not None:
                kwargs["reasoning_effort"] = reasoning_effort
            resp = client.chat.completions.create(**kwargs)
            usage = {}
            if resp.usage:
                details = getattr(resp.usage, "completion_tokens_details", None)
                usage = {
                    "prompt_tokens": resp.usage.prompt_tokens,
                    "completion_tokens": resp.usage.completion_tokens,
                    "reasoning_tokens": getattr(details, "reasoning_tokens", None),
                }
            return resp.choices[0].message.content, usage

    elif provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic()

        def ask(jpeg: bytes) -> tuple[str, dict]:
            resp = client.messages.create(
                model=model,
                max_tokens=64,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": base64.b64encode(jpeg).decode(),
                                },
                            },
                            {"type": "text", "text": PROMPT},
                        ],
                    }
                ],
            )
            usage = {
                "prompt_tokens": getattr(resp.usage, "input_tokens", None),
                "completion_tokens": getattr(resp.usage, "output_tokens", None),
                "reasoning_tokens": None,
            }
            return resp.content[0].text, usage

    elif provider == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client()

        def ask(jpeg: bytes) -> tuple[str, dict]:
            resp = client.models.generate_content(
                model=model,
                contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), PROMPT],
            )
            return resp.text, {}

    else:
        raise ValueError(f"Unknown provider {provider!r}")
    return ask


def parse_rating(text: str) -> float | None:
    match = re.search(r"\d+(?:\.\d+)?", text or "")
    if not match:
        return None
    value = float(match.group())
    return value if RATING_MIN <= value <= RATING_MAX else None


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["openai", "anthropic", "gemini"], required=True)
    parser.add_argument("--model", required=True, help="Provider's model name")
    parser.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORTS,
        default=None,
        help="Optional reasoning_effort for OpenAI reasoning models (e.g. none, low, medium)",
    )
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--limit", type=int, help="Only rate the first N images (for pilots)")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent API requests")
    args = parser.parse_args()

    safe_model = re.sub(r"[^A-Za-z0-9.-]+", "-", args.model)
    effort_tag = f"_effort-{args.reasoning_effort}" if args.reasoning_effort else ""
    out_path = PREDICTIONS_DIR / f"{args.provider}_{safe_model}{effort_tag}_zeroshot_{args.split}.csv"
    done = set(pd.read_csv(out_path)["index"]) if out_path.exists() else set()

    ds = load_split(args.split)
    n = min(args.limit, len(ds)) if args.limit else len(ds)
    todo = [i for i in range(n) if i not in done]
    print(f"{len(done)} already rated, {len(todo)} to go -> {out_path}")

    ask = make_client(args.provider, args.model, reasoning_effort=args.reasoning_effort)
    write_lock = threading.Lock()

    def rate_one(i: int) -> None:
        example = ds[i]
        jpeg = to_jpeg_bytes(example["image"])
        for attempt in range(args.retries):
            try:
                raw, usage = ask(jpeg)
                break
            except Exception as e:  # network / rate-limit errors: back off and retry
                print(f"[{i}] attempt {attempt + 1} failed: {e}")
                time.sleep(2**attempt * 5)
        else:
            return  # leave unrated; a rerun will retry it

        row = pd.DataFrame(
            [
                {
                    "index": i,
                    "human_rating": example[TARGET_COLUMN],
                    "predicted_rating": parse_rating(raw),
                    "raw_response": raw,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": usage.get("reasoning_tokens"),
                }
            ]
        )
        with write_lock:
            row.to_csv(out_path, mode="a", header=not out_path.exists(), index=False)

    if args.workers <= 1:
        for i in tqdm(todo):
            rate_one(i)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(rate_one, i) for i in todo]
            for fut in tqdm(as_completed(futures), total=len(futures)):
                fut.result()

    df = pd.read_csv(out_path).sort_values("index").reset_index(drop=True)
    df.to_csv(out_path, index=False)
    msg = f"Done: {len(df)} rows, {df['predicted_rating'].isna().sum()} unparseable answers"
    if "prompt_tokens" in df.columns and df["prompt_tokens"].notna().any():
        in_tok = int(df["prompt_tokens"].sum())
        out_tok = int(df["completion_tokens"].sum())
        r_tok = int(df["reasoning_tokens"].fillna(0).sum())
        msg += f" | tokens: {in_tok:,} in, {out_tok:,} out ({r_tok:,} reasoning)"
    print(msg)


if __name__ == "__main__":
    main()
