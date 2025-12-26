# context-window-viz

Visualize what's consuming your context window.

Analyze conversations to see token usage breakdown by role (system, user, assistant), content type (text, tool calls, images), and individual messages.

## Installation

```bash
pip install context-window-viz
```

Or from source:

```bash
git clone https://github.com/cognitioncommons/context-window-viz.git
cd context-window-viz
pip install -e .
```

## Usage

### Analyze Context Usage

```bash
# Basic analysis
context-window-viz analyze conversation.json

# Specify a model (affects token counting and context limits)
context-window-viz analyze --model gpt-4o conversation.json

# Output as JSON
context-window-viz analyze --json conversation.json
```

### Per-Message Breakdown

```bash
# Show each message's token usage
context-window-viz breakdown conversation.json

# Limit to first 10 messages
context-window-viz breakdown -n 10 conversation.json
```

### Tree Visualization

```bash
context-window-viz tree conversation.json
```

### HTML Report

```bash
# Generate interactive HTML report
context-window-viz html conversation.json -o report.html
```

### List Models

```bash
context-window-viz models
```

## Example Output

### Analysis

```
Context Window Analysis
Model: gpt-4-turbo | File: conversation.json

Overall Usage
████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░ 28.5%
36.5K / 128.0K tokens used
91.5K tokens available for output (max 4.0K)

    Tokens by Role
Role       Tokens   Percent
system      2.1K     5.8%   ██░░░░░░░░░░░░░░░░░░
user        8.4K    23.0%   █████░░░░░░░░░░░░░░░
assistant  24.2K    66.3%   █████████████░░░░░░░
tool        1.8K     4.9%   █░░░░░░░░░░░░░░░░░░░

    Tokens by Type
Type         Tokens   Count
text         32.4K      -
tool_calls    3.2K     12
images        0.9K      2

Summary
  Messages: 24
  Tool calls: 12
  Images: 2
```

### Breakdown

```
Message-by-Message Breakdown
Model: gpt-4-turbo

#   Role        Tokens   Content                                    Extras
0   system         423   You are a helpful assistant...
1   user           156   Can you help me analyze this data?
2   assistant      892   I'll help you analyze the data. Let me...  3 tools
3   tool           234   {"results": [...]}
4   assistant     1205   Based on the analysis...
```

## Supported Formats

### OpenAI Format

```json
[
  {"role": "system", "content": "You are a helpful assistant."},
  {"role": "user", "content": "Hello!"},
  {"role": "assistant", "content": "Hi there!"}
]
```

### With Tool Calls

```json
[
  {"role": "user", "content": "What's the weather?"},
  {
    "role": "assistant",
    "content": null,
    "tool_calls": [{
      "id": "call_123",
      "function": {"name": "get_weather", "arguments": "{\"city\": \"NYC\"}"}
    }]
  },
  {"role": "tool", "tool_call_id": "call_123", "content": "72F, sunny"}
]
```

### With Images (Vision)

```json
[
  {
    "role": "user",
    "content": [
      {"type": "text", "text": "What's in this image?"},
      {"type": "image_url", "image_url": {"url": "...", "detail": "high"}}
    ]
  }
]
```

### Anthropic Format

```json
{
  "content": [
    {"type": "text", "text": "Let me help with that."},
    {"type": "tool_use", "name": "search", "input": {"q": "test"}}
  ]
}
```

## Python API

```python
from context_window_viz import analyze_context, count_tokens

# Analyze a conversation
analysis = analyze_context("conversation.json", model="gpt-4-turbo")

print(f"Total tokens: {analysis.total_tokens}")
print(f"Usage: {analysis.usage_percent:.1f}%")
print(f"Available for output: {analysis.available_output}")

# Role breakdown
for role, tokens in analysis.role_breakdown.items():
    print(f"  {role}: {tokens}")

# Per-message stats
for msg in analysis.messages:
    print(f"[{msg.index}] {msg.role}: {msg.total_tokens} tokens")

# Count tokens directly
tokens = count_tokens("Hello, world!", model="gpt-4")
```

## Supported Models

| Model | Context Window | Output Limit |
|-------|----------------|--------------|
| gpt-4 | 8K | 8K |
| gpt-4-turbo | 128K | 4K |
| gpt-4o | 128K | 16K |
| gpt-4o-mini | 128K | 16K |
| gpt-3.5-turbo | 16K | 4K |
| claude-3-opus | 200K | 4K |
| claude-3-sonnet | 200K | 4K |
| claude-3.5-sonnet | 200K | 8K |
| gemini-1.5-pro | 1M | - |

## Image Token Estimation

Images are estimated based on OpenAI's vision pricing:
- Low detail: 85 tokens
- High detail: 85 + 170 per 512x512 tile

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions welcome! Please open an issue or submit a pull request.

Part of the [Cognition Commons](https://cognitioncommons.org) project.
