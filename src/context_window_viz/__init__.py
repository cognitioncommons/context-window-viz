"""
context-window-viz: Visualize what's consuming your context window.

Analyze and visualize token usage across conversation turns, showing
breakdown by role (system, user, assistant) and content type (text,
tool calls, images).
"""

__version__ = "0.1.0"

from .analyzer import (
    analyze_context,
    ContextAnalysis,
    MessageStats,
)
from .tokenizer import count_tokens, estimate_image_tokens

__all__ = [
    "analyze_context",
    "ContextAnalysis",
    "MessageStats",
    "count_tokens",
    "estimate_image_tokens",
]
