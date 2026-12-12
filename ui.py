"""The look of Zen AI's app: styles and the small hand-drawn pieces Streamlit doesn't have.

The design borrows from US banknotes, since the subject is US banks: the deep green of a note's back as the
background, pale currency-paper colour for text, the Treasury seal's green for normal things and the serial number's
red for danger, a fine engraved wave pattern under the name, Libre Caslon for the two big names, and Public Sans
(the US government's own typeface) for everything you read.
"""
import html
import math

PAPER = "#172720"      # background: the deep green of a banknote's back
PAPER_DEEP = "#1F332A"  # panels, a step lighter
INK = "#E8EBDF"        # main text: currency-paper colour
SEAL = "#86C2A2"       # Treasury seal green: normal, links, buttons
SERIAL = "#F07A6E"     # serial-number red: High, failed
AMBER = "#E7AE5E"      # Elevated
RULE = "#36503F"       # fine lines
MUTED = "#A9B8AD"      # secondary text
LEVEL = {"High": SERIAL, "Elevated": AMBER, "Low": SEAL}

FONTS = ("https://fonts.googleapis.com/css2?family=Libre+Caslon+Display&"
         "family=Public+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap")

CSS = f"""
<style>
@import url('{FONTS}');
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
[data-testid="stMarkdownContainer"], [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{
  font-family: 'Public Sans', system-ui, sans-serif;
}}
.stApp {{ background: {PAPER}; color: {INK}; }}
.stApp h1, .stApp h2 {{ font-family: 'Libre Caslon Display', Georgia, serif; font-weight: 400;
  color: {INK}; letter-spacing: 0; }}
.stApp h3 {{ font-family: 'Public Sans', system-ui, sans-serif; font-weight: 600; color: {INK}; letter-spacing: 0; }}
.stApp p, .stApp li {{ line-height: 1.6; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {MUTED}; font-size: 0.92rem; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"], .block-container {{ max-width: 1160px; padding-top: 2.2rem; }}
footer {{ visibility: hidden; }}
.stApp a {{ color: {SEAL}; text-decoration-thickness: 1px; text-underline-offset: 3px; }}
.stApp :focus-visible {{ outline: 2px solid {SEAL}; outline-offset: 2px; }}

/* tabs: a quiet row of words, the open one underlined in seal green */
[data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {RULE}; }}
button[data-baseweb="tab"] {{ padding: 0.4rem 0; background: transparent; }}
button[data-baseweb="tab"] p {{ font-size: 1rem; font-weight: 500; color: {MUTED}; }}
button[data-baseweb="tab"][aria-selected="true"] p {{ color: {INK}; font-weight: 600; }}
[data-baseweb="tab-highlight"] {{ background-color: {SEAL}; height: 2px; }}
[data-baseweb="tab-border"] {{ display: none; }}

[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; color: {INK}; }}
[data-testid="stChatMessage"] {{ background: transparent; border-bottom: 1px solid {RULE}; border-radius: 0; }}
[data-testid="stExpander"] details {{ border-color: {RULE}; background: {PAPER}; }}

.zen-mast {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem; flex-wrap: wrap; }}
.zen-mast h1 {{ font-size: 3.6rem; line-height: 1; margin: 0; padding: 0; }}
.zen-mast .tag {{ max-width: 34rem; color: {MUTED}; font-size: 1rem; line-height: 1.5; margin: 0.5rem 0 0; }}
.zen-mast .asof {{ color: {MUTED}; font-size: 0.9rem; text-align: right; }}
.zen-wave {{ display: block; width: 100%; height: 34px; margin: 1rem 0 1.4rem; }}
.zen-lede {{ font-size: 1.25rem; line-height: 1.6; color: {INK}; max-width: 52rem; margin: 0 0 1.6rem; }}
.zen-lede b {{ font-variant-numeric: tabular-nums; font-weight: 700; }}
.zen-lede .hi {{ color: {SERIAL}; }}
.zen-lede .el {{ color: {AMBER}; }}

.zen-bank h2 {{ font-size: 2.5rem; line-height: 1.1; margin: 0.6rem 0 0.2rem; padding: 0; }}
.zen-bank p {{ color: {MUTED}; margin: 0 0 1rem; font-size: 1rem; }}
.zen-failed {{ display: inline-block; border: 1.5px solid {SERIAL}; color: {SERIAL}; padding: 0.2rem 0.6rem;
  font-weight: 600; font-size: 0.95rem; margin-bottom: 1rem; }}

.zen-panel {{ background: {PAPER_DEEP}; padding: 1.3rem 1.4rem 1.2rem; height: 100%; }}
.zen-panel h3 {{ font-size: 1.1rem; margin: 0 0 0.8rem; padding: 0; color: {MUTED}; }}
.zen-big {{ font-size: 2.8rem; font-weight: 700; line-height: 1; font-variant-numeric: tabular-nums; }}
.zen-sub {{ color: {MUTED}; font-size: 0.95rem; margin: 0.35rem 0 1rem; line-height: 1.45; }}
.zen-note {{ color: {MUTED}; font-size: 0.85rem; line-height: 1.45; margin-top: 0.9rem; }}
.zen-reasons {{ margin: 0.2rem 0 0; padding: 0; list-style: none; }}
.zen-reasons li {{ display: flex; justify-content: space-between; gap: 1rem; padding: 0.45rem 0;
  border-top: 1px solid {RULE}; font-size: 0.95rem; }}
.zen-reasons li span:last-child {{ font-variant-numeric: tabular-nums; white-space: nowrap; color: {MUTED}; }}
.zen-reasons li b {{ color: {INK}; }}

.zen-pips {{ display: grid; grid-template-columns: repeat(8, 1fr); gap: 4px; margin: 0.2rem 0 0.2rem; }}
.zen-pip {{ border: 1.5px solid {RULE}; color: {MUTED}; text-align: center; font-size: 1.05rem; font-weight: 600;
  padding: 0.45rem 0; font-variant-numeric: tabular-nums; background: {PAPER}; }}
.zen-pip.on {{ color: {PAPER}; font-weight: 700; }}
.zen-pipscale {{ display: grid; grid-template-columns: repeat(8, 1fr); gap: 4px; font-size: 0.8rem; color: {MUTED}; }}
.zen-signs {{ width: 100%; border-collapse: collapse; margin-top: 0.4rem; font-size: 0.93rem; }}
.zen-signs td {{ border-top: 1px solid {RULE}; padding: 0.5rem 0.3rem 0.5rem 0; vertical-align: middle; }}
.zen-signs td.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.zen-signs .typ {{ color: {MUTED}; }}
.zen-dots {{ white-space: nowrap; letter-spacing: 2px; text-align: right; }}

.st-key-zen_answer {{ border-left: 3px solid {SEAL}; padding: 0.1rem 0 0.1rem 1rem; max-width: 46rem; }}
.zen-prose {{ max-width: 44rem; font-size: 1.02rem; line-height: 1.65; }}
.zen-prose h3 {{ font-size: 1.15rem; margin-top: 1.8rem; }}
@media (max-width: 640px) {{
  .zen-mast h1 {{ font-size: 2.6rem; }} .zen-bank h2 {{ font-size: 1.9rem; }} .zen-big {{ font-size: 2.2rem; }}
  .zen-mast .asof {{ text-align: left; }}
}}
</style>
"""


def esc(text):
    return html.escape(str(text))


def wave():
    """A fine engraved wave band, like the guilloché pattern on a banknote."""
    width, height, lines = 1200, 34, 7
    paths = []
    for n in range(lines):
        phase = n * math.pi / lines
        points = [f"{x},{height / 2 + (height / 2 - 2) * math.sin(x / 38 + phase) * math.cos(x / 210 - phase / 2):.1f}"
                  for x in range(0, width + 1, 6)]
        paths.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{SEAL}" stroke-width="0.7" '
                     f'stroke-opacity="{0.18 + 0.06 * (n % 3)}"/>')
    return (f'<svg class="zen-wave" viewBox="0 0 {width} {height}" preserveAspectRatio="none" aria-hidden="true">'
            + "".join(paths) + "</svg>")


def masthead(latest_quarter):
    return (f'<div class="zen-mast"><div><h1>Zen AI</h1><p class="tag">Early-warning scores for every US bank, from '
            f'the reports banks file with the FDIC, and answers from the regulators\' own reviews of the 2023 and 2024 '
            f'failures.</p></div><div class="asof">Bank reports up to {esc(latest_quarter)}<br>Screening scores, not '
            f'predictions</div></div>{wave()}')


def lede(o):
    return (f'<p class="zen-lede"><b>{o["banks"]:,}</b> banks reported to the FDIC for {esc(o["latest_quarter"])}. '
            f'<b class="hi">{o["bank_run_high"]}</b> show a high risk of an SVB-style bank run and '
            f'<b class="el">{o["bank_run_elevated"]}</b> an elevated one. <b>{o["classic_top_1_percent"]}</b> sit in the '
            f'riskiest 1% on the classic failure score.</p>')


def nice_date(iso):
    year, month, day = (int(x) for x in iso.split("-"))
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
              "November", "December"]
    return f"{day} {months[month - 1]} {year}"


def bank_header(risk):
    failed = (f'<div class="zen-failed">Failed on {nice_date(risk["failed_on"])}</div>' if risk.get("failed_on") else "")
    return (f'<div class="zen-bank"><h2>{esc(risk["name"].title() if risk["name"].isupper() else risk["name"])}</h2>'
            f'<p>{esc(risk["state"].title())}, {esc(risk["assets"])} in assets, {esc(risk["deposits"])} in deposits. '
            f'Report for {esc(risk["quarter"])}.</p>{failed}</div>')


def classic_panel(classic):
    pct = classic["riskier_than_percent_of_banks"]
    colour = SERIAL if pct >= 99 else AMBER if pct >= 95 else SEAL
    flag = {"riskiest 1%": "In the riskiest 1% of banks", "riskiest 5%": "In the riskiest 5% of banks",
            "not flagged": "Not flagged"}[classic["flag"]]
    # a 0-100 scale with the bank's place marked; the top 5% and top 1% shaded
    scale = (f'<svg viewBox="0 0 400 34" style="width:100%;height:auto;display:block" role="img" aria-label="Riskier than {pct:.1f}% of banks">'
             f'<rect x="0" y="12" width="400" height="8" fill="{PAPER}"/>'
             f'<rect x="380" y="12" width="16" height="8" fill="{AMBER}" fill-opacity="0.35"/>'
             f'<rect x="396" y="12" width="4" height="8" fill="{SERIAL}" fill-opacity="0.6"/>'
             f'<rect x="0" y="12" width="{4 * pct:.1f}" height="8" fill="{colour}" fill-opacity="0.85"/>'
             f'<path d="M{4 * pct:.1f} 10 l-5 -8 h10 z" fill="{INK}"/>'
             f'<text x="0" y="33" font-size="10" fill="{MUTED}">safest</text>'
             f'<text x="400" y="33" font-size="10" fill="{MUTED}" text-anchor="end">riskiest</text></svg><div style="height:0.8rem"></div>')
    reasons = "".join(f'<li><span>{esc(r["meaning"].capitalize())}</span><span><b>{r["this_bank"]}</b> vs '
                      f'{r["typical_bank"]}</span></li>' for r in classic["main_reasons"])
    reasons = (f'<p class="zen-sub" style="margin-bottom:0.3rem">What pushes it up most, this bank vs the typical bank:</p>'
               f'<ul class="zen-reasons">{reasons}</ul>') if reasons else ""
    return (f'<div class="zen-panel"><h3>Classic failure risk</h3><div class="zen-big" style="color:{colour}">'
            f'{pct:.1f}%</div><p class="zen-sub">Riskier than this share of US banks that quarter. {flag}.</p>{scale}'
            f'{reasons}<p class="zen-note">A model trained on the 2000 to 2012 failures (bad loans, thin capital). '
            f'It caught most later failures of that kind and missed SVB, Signature and First Republic.</p></div>')


SIGN_LABELS = {"uninsured_deposits_pct_of_deposits": ("Uninsured deposits", "% of deposits"),
               "hidden_bond_losses_pct_of_equity": ("Hidden bond losses", "% of equity"),
               "cash_and_sellable_bonds_pct_of_uninsured": ("Cash and sellable bonds", "% of uninsured deposits"),
               "deposit_change_last_quarter_pct": ("Deposits last quarter", "%")}


def _fmt(value, unit):
    if value is None:
        return "n/a"
    return f"{value:+.1f}%" if unit == "%" else f"{value:.1f}%"


def bank_run_panel(run):
    colour = LEVEL.get(run["level"], SEAL)
    pips = "".join(f'<div class="zen-pip{" on" if i <= run["points"] else ""}" '
                   f'style="{f"background:{colour};border-color:{colour}" if i <= run["points"] else ""}">{i}</div>'
                   for i in range(1, 9))
    scale = "".join(f"<span>{label}</span>" for label in ["Low", "", "", "Elevated", "", "High", "", ""])
    rows = []
    for key, sign in run["signs"].items():
        name, unit = SIGN_LABELS[key]
        typical = sign.get("typical_bank")
        dots = "".join(f'<span style="color:{colour if n < sign["points"] else RULE}">●</span>' for n in range(2))
        rows.append(f'<tr><td>{name}<br><span class="typ">{"change" if unit == "%" else unit}</span></td>'
                    f'<td class="num"><b>{_fmt(sign.get("value"), unit)}</b><br>'
                    f'<span class="typ">{"typical " + _fmt(typical, unit) if typical is not None else ""}</span></td>'
                    f'<td class="zen-dots" aria-label="{sign["points"]} of 2 points">{dots}</td></tr>')
    return (f'<div class="zen-panel"><h3>Bank-run risk</h3><div class="zen-big" style="color:{colour}">{esc(run["level"])}'
            f'</div><p class="zen-sub">{run["points"]} of 8 points. 3 or more is elevated, 5 or more is high.</p>'
            f'<div class="zen-pips" role="img" aria-label="{run["points"]} of 8 points">{pips}</div>'
            f'<div class="zen-pipscale">{scale}</div><table class="zen-signs">{"".join(rows)}</table>'
            f'<p class="zen-note">Points for what sank SVB: money above the insurance limit, losses hidden in bonds, '
            f'too little cash, deposits leaving. Designed after 2023.</p></div>')
