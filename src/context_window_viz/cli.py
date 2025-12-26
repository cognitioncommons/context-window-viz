"""
Command-line interface for context-window-viz.
"""

import json
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, BarColumn, TextColumn
from rich.text import Text
from rich.tree import Tree

from .analyzer import analyze_context, ContextAnalysis
from .tokenizer import list_models, get_context_window

console = Console()


def format_tokens(n: int) -> str:
    """Format token count with K/M suffixes."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def make_bar(used: int, total: int, width: int = 40) -> Text:
    """Create a colored progress bar."""
    if total == 0:
        return Text("-")

    percent = used / total
    filled = int(width * percent)

    # Color based on usage
    if percent < 0.5:
        color = "green"
    elif percent < 0.75:
        color = "yellow"
    elif percent < 0.9:
        color = "orange1"
    else:
        color = "red"

    bar = Text()
    bar.append("" * filled, style=f"bold {color}")
    bar.append("" * (width - filled), style="dim")
    bar.append(f" {percent:.1%}", style=color)

    return bar


@click.group()
def main():
    """
    Visualize what's consuming your context window.

    Analyze conversations to see token usage breakdown by role,
    content type, and individual messages.

    Examples:

        context-window-viz analyze conversation.json

        context-window-viz analyze --model gpt-4o messages.json

        context-window-viz breakdown conversation.json

        context-window-viz models
    """
    pass


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--model", "-m", default="gpt-4-turbo", help="Model for token counting")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON")
def analyze(file: str, model: str, as_json: bool):
    """
    Analyze context window usage for a conversation.
    """
    analysis = analyze_context(file, model)

    if as_json:
        output = {
            "model": analysis.model,
            "context_window": analysis.context_window,
            "total_tokens": analysis.total_tokens,
            "usage_percent": analysis.usage_percent,
            "available_tokens": analysis.available_tokens,
            "role_breakdown": analysis.role_breakdown,
            "type_breakdown": analysis.type_breakdown,
            "message_count": analysis.message_count,
            "tool_call_count": analysis.tool_call_count,
            "image_count": analysis.image_count,
        }
        console.print_json(json.dumps(output))
        return

    # Header
    console.print()
    console.print(f"[bold]Context Window Analysis[/bold]")
    console.print(f"[dim]Model: {analysis.model} | File: {file}[/dim]")
    console.print()

    # Usage bar
    console.print("[bold]Overall Usage[/bold]")
    console.print(make_bar(analysis.total_tokens, analysis.context_window))
    console.print(
        f"[dim]{format_tokens(analysis.total_tokens)} / {format_tokens(analysis.context_window)} tokens used[/dim]"
    )
    console.print(
        f"[dim]{format_tokens(analysis.available_output)} tokens available for output "
        f"(max {format_tokens(analysis.output_limit)})[/dim]"
    )
    console.print()

    # Role breakdown table
    table = Table(title="Tokens by Role", box=None)
    table.add_column("Role", style="cyan")
    table.add_column("Tokens", justify="right")
    table.add_column("Percent", justify="right")
    table.add_column("", width=30)

    for role, tokens in analysis.role_breakdown.items():
        if tokens > 0:
            pct = (tokens / analysis.total_tokens) * 100 if analysis.total_tokens > 0 else 0
            bar = make_bar(tokens, analysis.total_tokens, width=20)
            table.add_row(role, format_tokens(tokens), f"{pct:.1f}%", bar)

    console.print(table)
    console.print()

    # Type breakdown
    table = Table(title="Tokens by Type", box=None)
    table.add_column("Type", style="magenta")
    table.add_column("Tokens", justify="right")
    table.add_column("Count", justify="right")

    for content_type, tokens in analysis.type_breakdown.items():
        if tokens > 0:
            if content_type == "tool_calls":
                count = str(analysis.tool_call_count)
            elif content_type == "images":
                count = str(analysis.image_count)
            else:
                count = "-"
            table.add_row(content_type, format_tokens(tokens), count)

    console.print(table)
    console.print()

    # Summary stats
    console.print(f"[bold]Summary[/bold]")
    console.print(f"  Messages: {analysis.message_count}")
    console.print(f"  Tool calls: {analysis.tool_call_count}")
    console.print(f"  Images: {analysis.image_count}")


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--model", "-m", default="gpt-4-turbo", help="Model for token counting")
@click.option("--limit", "-n", type=int, help="Limit to N messages")
def breakdown(file: str, model: str, limit: Optional[int]):
    """
    Show per-message token breakdown.
    """
    analysis = analyze_context(file, model)

    console.print()
    console.print(f"[bold]Message-by-Message Breakdown[/bold]")
    console.print(f"[dim]Model: {model}[/dim]")
    console.print()

    # Create table
    table = Table(box=None)
    table.add_column("#", style="dim", justify="right")
    table.add_column("Role", style="cyan")
    table.add_column("Tokens", justify="right")
    table.add_column("Content", max_width=50)
    table.add_column("Extras", style="dim")

    messages = analysis.messages[:limit] if limit else analysis.messages
    running_total = 0

    for msg in messages:
        running_total += msg.total_tokens

        extras = []
        if msg.has_tools:
            extras.append(f"[yellow]{len(msg.tool_names)} tools[/yellow]")
        if msg.has_images:
            extras.append(f"[magenta]image[/magenta]")

        # Truncate preview
        preview = msg.content_preview[:50]
        if len(msg.content_preview) > 50:
            preview += "..."

        table.add_row(
            str(msg.index),
            msg.role,
            format_tokens(msg.total_tokens),
            preview or "[dim]<empty>[/dim]",
            " ".join(extras) if extras else "",
        )

    console.print(table)
    console.print()

    # Running total
    console.print(f"[dim]Total: {format_tokens(running_total)} tokens[/dim]")

    if limit and limit < len(analysis.messages):
        console.print(f"[dim]Showing {limit} of {len(analysis.messages)} messages[/dim]")


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--model", "-m", default="gpt-4-turbo", help="Model for token counting")
def tree(file: str, model: str):
    """
    Show context usage as a tree visualization.
    """
    analysis = analyze_context(file, model)

    # Build tree
    root = Tree(
        f"[bold]{file}[/bold] ({format_tokens(analysis.total_tokens)} tokens)"
    )

    # Add role branches
    for role, tokens in analysis.role_breakdown.items():
        if tokens > 0:
            pct = (tokens / analysis.total_tokens) * 100 if analysis.total_tokens > 0 else 0
            role_branch = root.add(
                f"[cyan]{role}[/cyan]: {format_tokens(tokens)} ({pct:.1f}%)"
            )

            # Add messages for this role
            role_messages = [m for m in analysis.messages if m.role.lower() == role]
            for msg in role_messages[:5]:  # Limit to 5 per role
                label = msg.content_preview[:40] or "<empty>"
                if len(msg.content_preview) > 40:
                    label += "..."
                role_branch.add(f"[dim]{format_tokens(msg.total_tokens)}[/dim] {label}")

            if len(role_messages) > 5:
                role_branch.add(f"[dim]... and {len(role_messages) - 5} more[/dim]")

    console.print()
    console.print(root)
    console.print()


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--model", "-m", default="gpt-4-turbo", help="Model for token counting")
@click.option("--output", "-o", type=click.Path(), help="Output HTML file")
def html(file: str, model: str, output: Optional[str]):
    """
    Generate an interactive HTML report.
    """
    analysis = analyze_context(file, model)

    html_content = generate_html_report(analysis, file)

    if output:
        Path(output).write_text(html_content)
        console.print(f"Report saved to {output}")
    else:
        console.print(html_content)


def generate_html_report(analysis: ContextAnalysis, filename: str) -> str:
    """Generate HTML visualization of context usage."""
    role_data = json.dumps(analysis.role_breakdown)
    type_data = json.dumps(analysis.type_breakdown)

    messages_html = ""
    for msg in analysis.messages:
        preview = msg.content_preview[:100] if msg.content_preview else "&lt;empty&gt;"
        extras = ""
        if msg.has_tools:
            extras += f'<span class="badge tool">{len(msg.tool_names)} tools</span>'
        if msg.has_images:
            extras += '<span class="badge image">image</span>'

        messages_html += f"""
        <tr>
            <td>{msg.index}</td>
            <td><span class="role-{msg.role}">{msg.role}</span></td>
            <td class="tokens">{msg.total_tokens:,}</td>
            <td class="preview">{preview}</td>
            <td>{extras}</td>
        </tr>
        """

    return f"""<!DOCTYPE html>
<html>
<head>
    <title>Context Window Analysis</title>
    <style>
        body {{
            font-family: system-ui, -apple-system, sans-serif;
            max-width: 1000px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        h1 {{ color: #333; }}
        .card {{
            background: white;
            border-radius: 8px;
            padding: 20px;
            margin: 20px 0;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        .progress {{
            height: 24px;
            background: #e0e0e0;
            border-radius: 12px;
            overflow: hidden;
        }}
        .progress-bar {{
            height: 100%;
            background: linear-gradient(90deg, #4caf50, #8bc34a);
            transition: width 0.3s;
        }}
        .progress-bar.warning {{ background: linear-gradient(90deg, #ff9800, #ffc107); }}
        .progress-bar.danger {{ background: linear-gradient(90deg, #f44336, #ff5722); }}
        .stats {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 15px;
        }}
        .stat {{
            text-align: center;
            padding: 15px;
            background: #f5f5f5;
            border-radius: 8px;
        }}
        .stat-value {{
            font-size: 24px;
            font-weight: bold;
            color: #333;
        }}
        .stat-label {{
            font-size: 12px;
            color: #666;
            text-transform: uppercase;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        th, td {{
            padding: 10px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        th {{ font-weight: 600; color: #666; }}
        .tokens {{ font-family: monospace; }}
        .preview {{ color: #666; font-size: 13px; max-width: 300px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
        .role-system {{ color: #9c27b0; }}
        .role-user {{ color: #2196f3; }}
        .role-assistant {{ color: #4caf50; }}
        .role-tool {{ color: #ff9800; }}
        .badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 11px;
            margin-right: 4px;
        }}
        .badge.tool {{ background: #fff3e0; color: #e65100; }}
        .badge.image {{ background: #e3f2fd; color: #1565c0; }}
    </style>
</head>
<body>
    <h1>Context Window Analysis</h1>
    <p style="color: #666;">Model: {analysis.model} | File: {filename}</p>

    <div class="card">
        <h3>Context Usage</h3>
        <div class="progress">
            <div class="progress-bar {'warning' if analysis.usage_percent > 50 else ''} {'danger' if analysis.usage_percent > 80 else ''}"
                 style="width: {min(analysis.usage_percent, 100):.1f}%"></div>
        </div>
        <p style="text-align: center; margin-top: 10px;">
            <strong>{analysis.total_tokens:,}</strong> / {analysis.context_window:,} tokens
            ({analysis.usage_percent:.1f}% used)
        </p>
    </div>

    <div class="card">
        <h3>Summary</h3>
        <div class="stats">
            <div class="stat">
                <div class="stat-value">{analysis.message_count}</div>
                <div class="stat-label">Messages</div>
            </div>
            <div class="stat">
                <div class="stat-value">{analysis.tool_call_count}</div>
                <div class="stat-label">Tool Calls</div>
            </div>
            <div class="stat">
                <div class="stat-value">{analysis.image_count}</div>
                <div class="stat-label">Images</div>
            </div>
            <div class="stat">
                <div class="stat-value">{analysis.available_output:,}</div>
                <div class="stat-label">Output Available</div>
            </div>
        </div>
    </div>

    <div class="card">
        <h3>Token Breakdown by Role</h3>
        <table>
            <tr><th>Role</th><th>Tokens</th><th>Percent</th></tr>
            {''.join(f'<tr><td class="role-{role}">{role}</td><td class="tokens">{tokens:,}</td><td>{(tokens/analysis.total_tokens*100):.1f}%</td></tr>' for role, tokens in analysis.role_breakdown.items() if tokens > 0)}
        </table>
    </div>

    <div class="card">
        <h3>Messages</h3>
        <table>
            <tr><th>#</th><th>Role</th><th>Tokens</th><th>Content</th><th>Extras</th></tr>
            {messages_html}
        </table>
    </div>
</body>
</html>"""


@main.command()
def models():
    """
    List supported models and their context windows.
    """
    from .tokenizer import CONTEXT_WINDOWS, OUTPUT_LIMITS

    table = Table(title="Supported Models")
    table.add_column("Model", style="cyan")
    table.add_column("Context Window", justify="right")
    table.add_column("Output Limit", justify="right")

    for model in sorted(CONTEXT_WINDOWS.keys()):
        if model == "default":
            continue
        ctx = CONTEXT_WINDOWS[model]
        out = OUTPUT_LIMITS.get(model, OUTPUT_LIMITS["default"])
        table.add_row(model, format_tokens(ctx), format_tokens(out))

    console.print(table)


if __name__ == "__main__":
    main()
