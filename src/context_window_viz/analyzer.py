"""
Context window analysis and statistics.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .tokenizer import (
    count_tokens,
    estimate_image_tokens,
    get_context_window,
    get_output_limit,
)


@dataclass
class MessageStats:
    """Statistics for a single message."""
    index: int
    role: str
    content_tokens: int = 0
    tool_tokens: int = 0
    image_tokens: int = 0
    total_tokens: int = 0
    content_preview: str = ""
    has_tools: bool = False
    has_images: bool = False
    tool_names: list[str] = field(default_factory=list)

    @property
    def breakdown(self) -> dict[str, int]:
        """Token breakdown by type."""
        return {
            "content": self.content_tokens,
            "tools": self.tool_tokens,
            "images": self.image_tokens,
        }


@dataclass
class ContextAnalysis:
    """Full context window analysis."""
    model: str
    messages: list[MessageStats] = field(default_factory=list)
    total_tokens: int = 0
    context_window: int = 0
    output_limit: int = 0

    # Breakdown by role
    system_tokens: int = 0
    user_tokens: int = 0
    assistant_tokens: int = 0
    tool_tokens: int = 0

    # Breakdown by type
    content_tokens: int = 0
    tool_call_tokens: int = 0
    image_tokens: int = 0

    # Counts
    message_count: int = 0
    tool_call_count: int = 0
    image_count: int = 0

    @property
    def usage_percent(self) -> float:
        """Percentage of context window used."""
        if self.context_window == 0:
            return 0.0
        return (self.total_tokens / self.context_window) * 100

    @property
    def available_tokens(self) -> int:
        """Tokens available for output."""
        return max(0, self.context_window - self.total_tokens)

    @property
    def available_output(self) -> int:
        """Tokens available for output (capped by model limit)."""
        return min(self.available_tokens, self.output_limit)

    @property
    def role_breakdown(self) -> dict[str, int]:
        """Token breakdown by role."""
        return {
            "system": self.system_tokens,
            "user": self.user_tokens,
            "assistant": self.assistant_tokens,
            "tool": self.tool_tokens,
        }

    @property
    def type_breakdown(self) -> dict[str, int]:
        """Token breakdown by content type."""
        return {
            "text": self.content_tokens,
            "tool_calls": self.tool_call_tokens,
            "images": self.image_tokens,
        }


def analyze_context(
    source: str | Path | dict | list,
    model: str = "gpt-4-turbo",
) -> ContextAnalysis:
    """
    Analyze context window usage for a conversation.

    Args:
        source: File path, JSON string, or parsed messages
        model: Model name for token counting and context limits

    Returns:
        ContextAnalysis with detailed breakdown
    """
    # Load data
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.exists():
            with open(path) as f:
                data = json.load(f)
        else:
            data = json.loads(source)
    else:
        data = source

    # Handle wrapped formats
    if isinstance(data, dict):
        if "messages" in data:
            data = data["messages"]
        elif "conversation" in data:
            data = data["conversation"]
        elif "content" in data:
            # Single Anthropic response
            data = [data]

    if not isinstance(data, list):
        data = [data]

    # Initialize analysis
    analysis = ContextAnalysis(
        model=model,
        context_window=get_context_window(model),
        output_limit=get_output_limit(model),
    )

    # Analyze each message
    for i, msg in enumerate(data):
        stats = analyze_message(msg, i, model)
        analysis.messages.append(stats)
        analysis.message_count += 1

        # Update totals
        analysis.total_tokens += stats.total_tokens
        analysis.content_tokens += stats.content_tokens
        analysis.tool_call_tokens += stats.tool_tokens
        analysis.image_tokens += stats.image_tokens

        # Update by role
        role = stats.role.lower()
        if role == "system":
            analysis.system_tokens += stats.total_tokens
        elif role == "user":
            analysis.user_tokens += stats.total_tokens
        elif role == "assistant":
            analysis.assistant_tokens += stats.total_tokens
        elif role == "tool":
            analysis.tool_tokens += stats.total_tokens

        # Update counts
        if stats.has_tools:
            analysis.tool_call_count += len(stats.tool_names)
        if stats.has_images:
            analysis.image_count += 1

    return analysis


def analyze_message(msg: dict, index: int, model: str) -> MessageStats:
    """
    Analyze a single message for token usage.

    Args:
        msg: Message dictionary
        index: Message index in conversation
        model: Model name for token counting

    Returns:
        MessageStats for the message
    """
    role = msg.get("role", "unknown")
    content = msg.get("content", "")

    stats = MessageStats(index=index, role=role)

    # Handle content
    if isinstance(content, str):
        stats.content_tokens = count_tokens(content, model)
        stats.content_preview = content[:100] + "..." if len(content) > 100 else content
    elif isinstance(content, list):
        # Multi-part content (OpenAI/Anthropic format)
        for part in content:
            if isinstance(part, dict):
                part_type = part.get("type", "")

                if part_type == "text":
                    text = part.get("text", "")
                    stats.content_tokens += count_tokens(text, model)
                    if not stats.content_preview:
                        stats.content_preview = text[:100] + "..." if len(text) > 100 else text

                elif part_type == "image_url":
                    # OpenAI image format
                    stats.has_images = True
                    detail = part.get("image_url", {}).get("detail", "auto")
                    # Estimate standard image size if dimensions not provided
                    stats.image_tokens += estimate_image_tokens(1024, 1024, detail, model)

                elif part_type == "image":
                    # Anthropic image format
                    stats.has_images = True
                    stats.image_tokens += estimate_image_tokens(1024, 1024, "high", model)

                elif part_type == "tool_use":
                    # Anthropic tool call
                    stats.has_tools = True
                    tool_name = part.get("name", "")
                    stats.tool_names.append(tool_name)
                    # Count tokens for tool call
                    tool_text = json.dumps({
                        "name": tool_name,
                        "input": part.get("input", {})
                    })
                    stats.tool_tokens += count_tokens(tool_text, model)

                elif part_type == "tool_result":
                    # Anthropic tool result
                    result = part.get("content", "")
                    if isinstance(result, str):
                        stats.content_tokens += count_tokens(result, model)

    # Handle OpenAI tool_calls
    tool_calls = msg.get("tool_calls", [])
    if tool_calls:
        stats.has_tools = True
        for tc in tool_calls:
            func = tc.get("function", {})
            tool_name = func.get("name", "")
            stats.tool_names.append(tool_name)

            # Count tokens for the tool call
            tool_text = json.dumps({
                "name": tool_name,
                "arguments": func.get("arguments", "{}")
            })
            stats.tool_tokens += count_tokens(tool_text, model)

    # Handle tool response messages
    if role == "tool":
        tool_call_id = msg.get("tool_call_id", "")
        if tool_call_id:
            # Add overhead for tool call ID
            stats.tool_tokens += count_tokens(tool_call_id, model)

    # Calculate total
    stats.total_tokens = stats.content_tokens + stats.tool_tokens + stats.image_tokens

    # Add message overhead (role, structure)
    # OpenAI adds ~4 tokens per message for formatting
    stats.total_tokens += 4

    return stats
