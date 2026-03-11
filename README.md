# llm-token-counter

A lightweight Python CLI and library to **count tokens for LLM prompts** using [tiktoken](https://github.com/openai/tiktoken). Supports GPT-4o, GPT-4, GPT-3.5, and other OpenAI model encodings.

Useful for:
- Estimating costs before sending prompts
- Enforcing context-window limits in your app
- Debugging why a prompt is getting truncated

---

## Installation

```bash
pip install tiktoken
# then clone or copy token_counter.py into your project
```

---

## CLI Usage

```bash
# Count tokens for a string
python token_counter.py "Explain transformers in one paragraph."

# Specify model
python token_counter.py "Your prompt here" --model gpt-4

# Pipe input
cat my_prompt.txt | python token_counter.py --model gpt-3.5-turbo

# Show estimated cost (e.g. $0.005 per 1K tokens)
python token_counter.py "Long document..." --model gpt-4o --cost 0.005

# Use a tiktoken encoding name directly
python token_counter.py "Hello" --encoding o200k_base
```

### Example Output

```
Model/Encoding : gpt-4o
Characters     : 38
Tokens         : 7
Est. Cost      : $0.000035  (@ $0.005/1K tokens)
```

---

## Library Usage

```python
from token_counter import count_tokens, count_tokens_batch, estimate_cost

# Single string
n = count_tokens("Hello, world!", model="gpt-4o")
print(n)  # 4

# Batch — efficient for many strings
counts = count_tokens_batch(["Hello", "How are you?", "Explain AI."], model="gpt-4")
print(counts)  # [1, 4, 3]

# Cost estimate
cost = estimate_cost(1500, cost_per_1k=0.005)
print(f"${cost}")  # $0.0075
```

---

## Supported Models

| Model Prefix       | Encoding        |
|--------------------|-----------------|
| `gpt-4o`, `o1`, `o3` | `o200k_base`  |
| `gpt-4`, `gpt-3.5`, `text-embedding` | `cl100k_base` |
| `text-davinci`     | `p50k_base`     |
| `gpt-2`            | `r50k_base`     |

Unknown models fall back to `cl100k_base`.

---

## Requirements

- Python 3.10+
- `tiktoken`

---

## License

MIT
