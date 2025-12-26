"""
Token counting for context window analysis.
"""

import tiktoken
from typing import Optional

# Model to encoding mapping
MODEL_ENCODINGS = {
    # OpenAI GPT-4 family
    "gpt-4": "cl100k_base",
    "gpt-4-turbo": "cl100k_base",
    "gpt-4-turbo-preview": "cl100k_base",
    "gpt-4o": "cl100k_base",
    "gpt-4o-mini": "cl100k_base",
    # OpenAI GPT-3.5
    "gpt-3.5-turbo": "cl100k_base",
    "gpt-3.5-turbo-16k": "cl100k_base",
    # Claude (approximation - uses similar BPE)
    "claude-3-opus": "cl100k_base",
    "claude-3-sonnet": "cl100k_base",
    "claude-3-haiku": "cl100k_base",
    "claude-3.5-sonnet": "cl100k_base",
    # Default
    "default": "cl100k_base",
}

# Context window sizes
CONTEXT_WINDOWS = {
    # OpenAI
    "gpt-4": 8192,
    "gpt-4-32k": 32768,
    "gpt-4-turbo": 128000,
    "gpt-4-turbo-preview": 128000,
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "gpt-3.5-turbo": 16385,
    "gpt-3.5-turbo-16k": 16385,
    # Claude
    "claude-3-opus": 200000,
    "claude-3-sonnet": 200000,
    "claude-3-haiku": 200000,
    "claude-3.5-sonnet": 200000,
    # Gemini
    "gemini-pro": 32768,
    "gemini-1.5-pro": 1000000,
    "gemini-1.5-flash": 1000000,
    # Mistral
    "mistral-large": 32768,
    "mistral-medium": 32768,
    "mistral-small": 32768,
    # Default
    "default": 128000,
}

# Output token limits
OUTPUT_LIMITS = {
    "gpt-4": 8192,
    "gpt-4-turbo": 4096,
    "gpt-4o": 16384,
    "gpt-4o-mini": 16384,
    "gpt-3.5-turbo": 4096,
    "claude-3-opus": 4096,
    "claude-3-sonnet": 4096,
    "claude-3-haiku": 4096,
    "claude-3.5-sonnet": 8192,
    "default": 4096,
}


_encoding_cache = {}


def get_encoding(model: str = "default") -> tiktoken.Encoding:
    """Get the tiktoken encoding for a model."""
    encoding_name = MODEL_ENCODINGS.get(model, MODEL_ENCODINGS["default"])

    if encoding_name not in _encoding_cache:
        _encoding_cache[encoding_name] = tiktoken.get_encoding(encoding_name)

    return _encoding_cache[encoding_name]


def count_tokens(text: str, model: str = "default") -> int:
    """
    Count tokens in text for a given model.

    Args:
        text: The text to count tokens for
        model: Model name for encoding selection

    Returns:
        Number of tokens
    """
    if not text:
        return 0

    encoding = get_encoding(model)
    return len(encoding.encode(text))


def estimate_image_tokens(
    width: int,
    height: int,
    detail: str = "auto",
    model: str = "gpt-4o"
) -> int:
    """
    Estimate tokens for an image.

    Based on OpenAI's vision pricing:
    - Low detail: 85 tokens
    - High detail: 85 + 170 * tiles (where tiles = ceil(width/512) * ceil(height/512))

    Args:
        width: Image width in pixels
        height: Image height in pixels
        detail: "low", "high", or "auto"
        model: Model name

    Returns:
        Estimated token count
    """
    import math

    BASE_TOKENS = 85
    TILE_TOKENS = 170
    TILE_SIZE = 512
    MAX_SIZE = 2048

    # Low detail is always 85 tokens
    if detail == "low":
        return BASE_TOKENS

    # Scale image if larger than max size
    if width > MAX_SIZE or height > MAX_SIZE:
        scale = MAX_SIZE / max(width, height)
        width = int(width * scale)
        height = int(height * scale)

    # Calculate tiles
    tiles_x = math.ceil(width / TILE_SIZE)
    tiles_y = math.ceil(height / TILE_SIZE)
    total_tiles = tiles_x * tiles_y

    return BASE_TOKENS + (TILE_TOKENS * total_tiles)


def get_context_window(model: str) -> int:
    """Get the context window size for a model."""
    return CONTEXT_WINDOWS.get(model, CONTEXT_WINDOWS["default"])


def get_output_limit(model: str) -> int:
    """Get the output token limit for a model."""
    return OUTPUT_LIMITS.get(model, OUTPUT_LIMITS["default"])


def list_models() -> list[str]:
    """List all known models."""
    return sorted(set(CONTEXT_WINDOWS.keys()) - {"default"})
