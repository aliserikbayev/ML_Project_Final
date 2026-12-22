"""Render the two audit charts with the Python standard library."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

NAVY = "#102a43"
STEEL = "#476177"
TEAL = "#00796b"
ORANGE = "#bf4a16"
LINE = "#d8e4ed"
LABELS = ["Normal", "Water & sediment", "Safety valve", "Severe slugging",
          "Flow instability", "Productivity loss", "Fast restriction", "Choke scaling",
          "Hydrate, production", "Hydrate, service"]


class Chart:
    def __init__(self, w, h, title):
        self.out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
                    f'width="{w}" height="{h}" font-family="Arial, sans-serif">',
                    f'<title>{escape(title)}</title>']
        self.rect(0, 0, w, h, "#ffffff")
        self.text(36, 48, title, 29, bold=True)

    def rect(self, x, y, w, h, color):
        self.out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def text(self, x, y, label, size=15, color=NAVY, anchor="start", bold=False):
        weight = 700 if bold else 400
        self.out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                        f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(label))}</text>')

    def finish(self):
        return "\n".join(self.out + ["</svg>", ""])


def confusion(report):
    selected = report["selected"]
    fig = Chart(1250, 735, "Where did the ten-class classifier make mistakes?")
    fig.text(36, 80, "Test windows by actual class (rows) and predicted class ID (columns). "
             "Cells show the percentage of each row.", 17, STEEL)
    for side, name in enumerate(["demo", selected]):
        x = 279 + side * 481
        matrix = report["models"][name]["test"]["confusion_matrix"]
        fig.text(x, 128, ("Deployed model" if not side else "Validation choice") +
                 "  /  " + name, 19, TEAL if not side else ORANGE, bold=True)
        for j in range(10):
            fig.text(x + 22 + j * 45, 165, j, 15, STEEL, "middle", True)
        for i, row in enumerate(matrix):
            y = 178 + i * 46
            total = sum(row)
            if side == 0:
                fig.text(36, y + 28, f"{i}   {LABELS[i]}", 15)
                fig.text(261, y + 28, f"{total:,}", 14, STEEL, "end")
            for j, count in enumerate(row):
                p = count / total if total else 0
                dark = p >= 0.50
                if i == j:
                    fill = TEAL if dark else ("#a6e1d7" if p >= .1 else "#e0f3ef")
                else:
                    fill = "#a03b16" if dark else ("#f5b698" if p >= .1 else "#f1f5f9")
                label = ("–" if not count else "<0.1" if p < .001 else
                         ">99" if .99 < p < 1 else f"{100*p:.1f}".removesuffix(".0"))
                fig.rect(x + j*45, y, 43, 44, fill)
                fig.text(x+21+j*45, y+27, label, 13, "white" if dark else NAVY, "middle", dark)
    fig.text(262, 165, "Count", 14, STEEL, "end", True)
    fig.text(36, 676, "Green marks correct predictions. Rust highlights large errors. A dash means zero windows.", 16, STEEL)
    fig.text(36, 704, "Class 0 in a fault row means the score stayed below the alarm threshold.", 16, STEEL)
    return fig.finish()


def curves(report):
    fig = Chart(1100, 590, "How well do the scores separate abnormal windows?")
    fig.text(36, 80, "All seven test wells   /   Each point shows the highest precision at or above a given recall.", 16, STEEL)
    pairs = [(report["selected"], ORANGE), ("demo", TEAL)]
    for k in range(6):
        x, y = 90 + 116*k, 500 - 72*k
        fig.rect(90, y, 580, 1, LINE)
        fig.rect(x, 140, 1, 360, LINE)
        fig.text(79, y+5, f"{20*k}%", 14, STEEL, "end")
        fig.text(x, 526, f"{20*k}%", 14, STEEL, "middle")
    fig.text(90, 123, "Precision", 15, NAVY, bold=True)
    fig.text(380, 559, "Recall", 15, NAVY, "middle", True)
    prev = report["models"]["demo"]["test"]["pr"]["prevalence"]
    fig.out.append(f'<path d="M90 {500-360*prev:.1f} h580" stroke="{STEEL}" '
                   'stroke-width="2" stroke-dasharray="6,6"/>')
    for i, (name, color) in enumerate(pairs):
        result = report["models"][name]["test"]
        points = result["pr"]["precision"][::5]
        coords = " ".join(f"{90+29*j},{500-360*p:.1f}" for j,p in enumerate(points))
        fig.out.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3"/>')
        y = 184 + 93*i
        fig.rect(732, y-12, 20, 5, color)
        fig.text(764, y, name, 18, color, bold=True)
        ap = result["anomaly_average_precision"]
        fig.text(764, y+29, f"Average precision   {ap:.3f}", 16)
    fig.text(732, 373, "Constant score", 18, STEEL, bold=True)
    fig.text(732, 403, f"Abnormal share   {prev:.3f}", 16)
    fig.text(732, 468, "AP uses all original scores.", 15, STEEL)
    fig.text(732, 493, "The plot samples recall every 5%.", 15, STEEL)
    return fig.finish()



def comparison(report):
    fig = Chart(1150, 466, "Did the new models improve the alarm system?")
    fig.text(36, 80, "Test results across 27 labeled events, 9 transitions and 238.35 hours of normal operation.", 17, STEEL)
    columns = [(280, "Detected", 27), (495, "Correct type", 27),
               (710, "Early", 9), (925, "False alerts", 200)]
    for start, title, _ in columns:
        fig.text(start, 129, title, 17, bold=True)
    for i, (name, entry) in enumerate(report["models"].items()):
        r = entry["test"]
        row_y = 170 + i*50
        vals = [r["event_records"]-r["missed_events"], r["correctly_typed_events"],
                r["early_openings"], r["false_alerts"]]
        selected = name == report["selected"]
        if selected:
            fig.rect(26, row_y-27, 1098, 44, "#eaf2f8")
        fig.text(36, row_y, name, 17, NAVY, bold=selected or name == "demo")
        for (x, title, den), v in zip(columns, vals):
            fig.rect(x, row_y-12, 134, 12, "#e0e8ee")
            if v:
                fig.rect(x, row_y-12, 134*v/den, 12, ORANGE if title == "False alerts" else TEAL)
            fig.text(x+146, row_y, v, 16, bold=True)
    fig.text(36, 430, "Highlight marks the validation choice. A shorter orange bar means fewer false alarms.", 16, STEEL)
    return fig.finish()


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "artifacts" / "well_audit"
    data = json.loads((folder / "metrics.json").read_text())
    for name, render in [("confusion", confusion), ("precision-recall", curves),
                         ("comparison", comparison)]:
        (folder / (name + ".svg")).write_text(render(data), encoding="utf-8")
