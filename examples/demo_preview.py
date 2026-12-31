"""Read-only HTML rendering of recorded demo messages, not a Telegram client."""
from dataclasses import dataclass
from html import escape


@dataclass(frozen=True)
class Interaction:
    kind: str
    text: str
    buttons: tuple[str, ...] = ()
    attachment: str = ""
    reply: str = ""


_STYLES = """
:root { color-scheme: light; font: 16px/1.55 -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background: #edf1ef; color: #202f2a; }
* { box-sizing: border-box; }
body { margin: 0; padding: 28px 16px 48px; }
main { max-width: 660px; margin: auto; }
header { padding: 8px 8px 20px; border-bottom: 1px solid #cbd7d0; margin-bottom: 24px; }
.eyebrow { font: 600 11px/1.5 monospace; color: #346c55; letter-spacing: .14em;
           text-transform: uppercase; }
h1 { font-size: clamp(26px, 5vw, 36px); line-height: 1.15; margin: 10px 0 12px; }
header p, footer { font-size: 13px; color: #526760; }
.card { width: fit-content; max-width: min(92%, 580px); background: white; border-radius: 3px 13px 13px 13px;
        border: 1px solid #d0dcd5; margin: 14px 0; padding: 12px 16px; overflow-wrap: anywhere; }
.owner { margin-left: auto; background: #dcf3e4; border-color: #b0d6bc; border-radius: 13px 3px 13px 13px; }
.approval { border-left: 4px solid #b57621; background: #fffaf0; }
.confirmation { padding: 4px 12px; background: transparent; border: 0; color: #49695a;
                font-size: 13px; margin: 5px auto; }
.confirmation .label { display: none; }
.label { color: #3b765b; font-size: 11px; letter-spacing: .08em; font-weight: bold; text-transform: uppercase; }
.approval .label { color: #8e5416; }
.message { white-space: pre-wrap; margin: 6px 0 0; }
.attachment, .quote { background: rgba(24, 85, 60, .06); border-left: 3px solid #559b7a;
                      padding: 6px 9px; margin: 8px 0; font-size: 13px; white-space: pre-wrap; }
.file .message { font: 13px/1.6 ui-monospace, SFMono-Regular, monospace; }
.actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }
.action { color: #226343; background: #e7f3ec; border: 1px solid #c1dfcb; border-radius: 6px;
          font-size: 13px; padding: 6px 10px; }
footer { margin-top: 32px; padding: 12px 8px; border-top: 1px solid #cbd7d0; }
@media (max-width: 420px) {
    body { padding: 16px 9px 28px; }
    .card { max-width: 96%; padding: 10px 12px; }
}
"""


def render_preview(interactions):
    classes = {"You": "owner", "Approval required": "approval",
               "Delivered file": "file", "Confirmation": "confirmation"}
    cards = []
    for event in interactions:
        kind = classes.get(event.kind, "bot")
        quote = f'<div class="quote">Reply to: {escape(event.reply)}</div>' if event.reply else ""
        attachment = (f'<div class="attachment">File · {escape(event.attachment)}</div>'
                      if event.attachment else "")
        actions = "".join(f'<span class="action">{escape(label)}</span>' for label in event.buttons)
        cards.append(f'<article class="card {kind}"><div class="label">{escape(event.kind)}</div>'
                     f'{quote}{attachment}<p class="message">{escape(event.text)}</p>'
                     + (f'<div class="actions">{actions}</div>' if actions else "") + '</article>')
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">'
            f"<title>openclawde · offline demo</title><style>{_STYLES}</style></head>\n"
            '<body><main><header><div class="eyebrow">openclawde / lab notes</div>'
            "<h1>A little lab, in your pocket.</h1>"
            "<p>A recorded run of the local demo: synthetic sensor data, scripted model responses "
            "and a simulated private Telegram chat. The job processes, local tools and file reads "
            "and writes are real. Buttons here are a read-only replay.</p></header>\n"
            + "\n".join(cards)
            + "<footer>Offline illustration, not a live Telegram conversation. "
              "No model or Telegram API requests were made.</footer></main></body></html>\n")
