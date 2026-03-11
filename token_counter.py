"""
llm-token-counter
=================
Count tokens for LLM prompts using tiktoken.
Supports OpenAI model encodings (cl100k_base, o200k_base, p50k_base, r50k_base).

Usage (CLI):
    python token_counter.py "Your text here"
    python token_counter.py "Your text here" --model gpt-4o
    echo "pipe input" | python token_counter.py --model gpt-3.5-turbo

Usage (library):
    from token_counter import count_tokens, count_tokens_batch
    n = count_tokens("Hello, world!", model="gpt-4o")
    print(n)  # 4
"""

import sys
import argparse
from typing import Union

try:
    import tiktoken
except ImportError:
    print("Error: tiktoken not installed. Run: pip install tiktoken", file=sys.stderr)
    sys.exit(1)

# Maps model name prefixes to tiktoken encoding names
MODEL_ENCODING_MAP = {
    "gpt-4o":         "o200k_base",
    "o1":             "o200k_base",
    "o3":             "o200k_base",
    "gpt-4":          "cl100k_base",
    "gpt-3.5":        "cl100k_base",
    "text-embedding": "cl100k_base",
    "gpt-2":          "r50k_base",
    "text-davinci":   "p50k_base",
}

DEFAULT_ENCODING = "cl100k_base"


def get_encoding(model: str) -> tiktoken.Encoding:
    """Return the tiktoken encoding for the given model name."""
    # Try exact tiktoken model lookup first
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        pass
    # Fallback: prefix match
    for prefix, enc_name in MODEL_ENCODING_MAP.items():
        if model.startswith(prefix):
            return tiktoken.get_encoding(enc_name)
    return tiktoken.get_encoding(DEFAULT_ENCODING)


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count the number of tokens in a string for the given model."""
    enc = get_encoding(model)
    return len(enc.encode(text))


def count_tokens_batch(texts: list[str], model: str = "gpt-4o") -> list[int]:
    """Count tokens for a list of strings. More efficient than calling count_tokens in a loop."""
    enc = get_encoding(model)
    return [len(enc.encode(t)) for t in texts]


def estimate_cost(token_count: int, model: str = "gpt-4o",
                  cost_per_1k: float = 0.005) -> float:
    """Rough cost estimate in USD given a token count and cost per 1K tokens."""
    return round((token_count / 1000) * cost_per_1k, 6)


def main():
    parser = argparse.ArgumentParser(
        description="Count LLM tokens for any text using tiktoken.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python token_counter.py "Hello, world!"
  python token_counter.py "Your prompt" --model gpt-4
  echo "piped text" | python token_counter.py
  python token_counter.py --model gpt-3.5-turbo --cost 0.002 "Long document..."
        """,
    )
    parser.add_argument(
        "text",
        nargs="?",
        default=None,
        help="Text to tokenize (reads from stdin if omitted)",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o",
        help="Model name for encoding selection (default: gpt-4o)",
    )
    parser.add_argument(
        "--cost",
        type=float,
        default=None,
        metavar="USD_PER_1K",
        help="Optional: show estimated cost at this rate per 1K tokens",
    )
    parser.add_argument(
        "--encoding",
        default=None,
        help="Override: use a specific tiktoken encoding name directly",
    )
    args = parser.parse_args()

    # Read input text
    if args.text:
        text = args.text
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        parser.print_help()
        sys.exit(0)

    # Count
    if args.encoding:
        enc = tiktoken.get_encoding(args.encoding)
        tokens = enc.encode(text)
        model_label = f"encoding:{args.encoding}"
    else:
        enc = get_encoding(args.model)
        tokens = enc.encode(text)
        model_label = args.model

    token_count = len(tokens)

    print(f"Model/Encoding : {model_label}")
    print(f"Characters     : {len(text):,}")
    print(f"Tokens         : {token_count:,}")

    if args.cost is not None:
        cost = estimate_cost(token_count, args.model, args.cost)
        print(f"Est. Cost      : ${cost:.6f}  (@ ${args.cost}/1K tokens)")


if __name__ == "__main__":
    main()
