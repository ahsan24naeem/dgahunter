"""Gradio dashboard mounted at /ui: score domains and see which characters looked unnatural."""
from __future__ import annotations

import gradio as gr
import pandas as pd

EXAMPLES = "google.com\nwikipedia.org\nstackoverflow.com\nxjw9qk2h1vbz3.net\nkqmfcxwztepl.ru\nwww.paypal-login-secure.com"
COLUMNS = ["domain", "risk", "dga_probability", "verdict", "baseline", "charlm", "lm_log_perplexity"]


def build_ui(get_service, score_fn) -> gr.Blocks:
    def run(text: str):
        domains = [d.strip() for d in text.splitlines() if d.strip()][:200]
        if not domains:
            raise gr.Error("Enter at least one domain")
        try:
            preds = score_fn(get_service(), domains, True, "ui")
        except ValueError as e:
            raise gr.Error(str(e)) from e
        rows = [{
            "domain": p["normalised_domain"], "risk": p["risk"], "dga_probability": round(p["dga_probability"], 4),
            "verdict": "DGA" if p["is_dga"] else "benign",
            "baseline": p["model_scores"].get("baseline"), "charlm": p["model_scores"].get("charlm"),
            "lm_log_perplexity": p["lm_log_perplexity"],
        } for p in preds]
        first = preds[0]
        # surprise in nats (~0-7) scaled to 0-1 for the colour scale
        highlight = [(c["char"], round(min(c["surprise"] / 6.0, 1.0), 2)) for c in first.get("char_surprise", [])]
        return pd.DataFrame(rows, columns=COLUMNS), highlight, f"Character surprise for **{first['text']}**"

    with gr.Blocks(title="DGAHunter") as ui:
        gr.Markdown(
            "# DGAHunter\nDetect malware-generated (DGA) domains from raw characters. "
            "One domain per line. Decision model: char n-gram classifier; explanation: generative char-LM. "
            "API docs at [/docs](/docs), metrics at [/metrics](/metrics)."
        )
        box = gr.Textbox(label="Domains", lines=6, value=EXAMPLES)
        btn = gr.Button("Score", variant="primary")
        table = gr.Dataframe(label="Predictions", headers=COLUMNS, interactive=False)
        caption = gr.Markdown()
        surprise = gr.HighlightedText(label="Per-character surprise (higher = less like a normal domain)",
                                      combine_adjacent=False, show_legend=False)
        btn.click(run, inputs=box, outputs=[table, surprise, caption])
    return ui
