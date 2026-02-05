from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich import box

from employment_ai_traits.live_rolling import LiveRollingAnalyzer, RollingConfig

console = Console()

def pct(x):
    if x is None:
        return "—"
    try:
        return f"{float(x)*100:.1f}%"
    except Exception:
        return "—"

def build_traits_table(traits: dict) -> Table:
    t = Table(title="Predicted Personality Traits (Proxies)", box=box.ROUNDED)
    t.add_column("Trait", style="bold")
    t.add_column("Score", justify="right")
    t.add_column("Note")

    t.add_row("Openness", pct(traits.get("openness_proxy")), "Not implemented yet" if traits.get("openness_proxy") is None else "")
    t.add_row("Conscientiousness", pct(traits.get("conscientiousness_proxy")), "Not implemented yet" if traits.get("conscientiousness_proxy") is None else "")
    t.add_row("Extraversion", pct(traits.get("extraversion_proxy")), "From energy + activity")
    t.add_row("Agreeableness", pct(traits.get("agreeableness_proxy")), "From politeness language")
    t.add_row("Neuroticism", pct(traits.get("neuroticism_proxy")), "From stress proxy")

    note = traits.get("_note", "")
    if note:
        t.caption = note

    return t

def build_indicators_table(indicators: list) -> Table:
    t = Table(title="Style Indicators", box=box.ROUNDED)
    t.add_column("Indicator", style="bold")
    t.add_column("Confidence", justify="right")
    t.add_column("Hint")

    if not indicators:
        t.add_row("—", "—", "No strong indicators detected.")
        return t

    for it in indicators:
        t.add_row(
            str(it.get("label", "—")),
            pct(it.get("confidence")),
            str(it.get("hint", "")),
        )
    return t

def build_validation_table(out: dict) -> Table:
    emotions = out.get("emotions", {}) or {}
    speech = out.get("speech_patterns", {}) or {}
    text = out.get("text_signals", {}) or {}

    t = Table(title="Validation / Debug Signals", box=box.SIMPLE)
    t.add_column("Group", style="bold")
    t.add_column("Key")
    t.add_column("Value", justify="right")

    # emotions
    for k in ["stress", "arousal", "valence"]:
        if k in emotions:
            t.add_row("emotion", k, str(emotions.get(k)))

    # speech
    for k in ["energy_rms", "pause_ratio", "pace_proxy"]:
        if k in speech:
            t.add_row("speech", k, str(speech.get(k)))

    # text
    for k in ["has_text", "word_count", "filler_score", "hedging", "politeness"]:
        if k in text:
            t.add_row("text", k, str(text.get(k)))

    t.add_row("meta", "duration_s", str(out.get("duration_s", "—")))
    return t

def render_output(out: dict):
    # Clear-ish separation each cycle
    console.rule("[bold]Live Update[/bold]")

    traits = out.get("big_five_proxy") or {}
    indicators = out.get("style_indicators") or []
    transcript = (out.get("transcript") or "").strip()
    warnings = out.get("warnings") or []

    # Top row: Traits + Indicators side-by-side
    left = build_traits_table(traits)
    right = build_indicators_table(indicators)
    console.print(Columns([left, right], equal=True, expand=True))

    # Transcript panel
    if transcript:
        console.print(Panel(transcript, title="Transcript (last window)", box=box.ROUNDED))
    else:
        console.print(Panel("—", title="Transcript (last window)", box=box.ROUNDED))

    # Warnings
    if warnings:
        warn_text = "\n".join(f"- {w}" for w in warnings)
        console.print(Panel(Text(warn_text), title="Warnings", border_style="yellow", box=box.ROUNDED))

    # Bottom: Validation signals
    console.print(build_validation_table(out))
   


def main():
    cfg = RollingConfig(window_seconds=10.0, hop_seconds=5.0)
    analyzer = LiveRollingAnalyzer(cfg=cfg, whisper_model="small", device="cpu", compute_asr=True)

    console.print("[bold green]Listening...[/bold green] (Ctrl+C to stop)")
    for out in analyzer.run():
        render_output(out)

if __name__ == "__main__":
    main()
