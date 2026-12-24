import html
import json
import random
import sys
from pathlib import Path

import pandas as pd

from judge_stix import evidence
from eda_lite.config import load_project


ROOT = Path("runs/stix_development_summary")
OUT = ROOT / "human"

CRITERIA = {
    "question": "Forschungsfrage",
    "data": "Datenaufbereitung",
    "plots": "Visualisierung",
    "interpretation": "Interpretation",
    "clarity": "Nachvollziehbarkeit",
    "conclusion": "Schlussfolgerung",
}

RUBRIC = {
    "question": "Werden alle Teile der Forschungsfrage beantwortet?",
    "data": "Werden Datentypen, fehlende Werte und Duplikate sinnvoll behandelt?",
    "plots": "Sind die Diagramme lesbar, geeignet und korrekt beschriftet?",
    "interpretation": "Werden beobachtete Entwicklungen schriftlich interpretiert?",
    "clarity": "Ist die Analyse logisch und verstaendlich aufgebaut?",
    "conclusion": "Gibt es ein begruendetes Fazit mit relevanten Einschraenkungen?",
}


def prepare():
    OUT.mkdir(exist_ok=True)

    df = pd.read_csv(ROOT / "details.csv")
    question = load_project("stix_flares").config.research_question

    rng = random.Random(42)
    selected = []

    for method, group in df.groupby("method"):
        if method in ["tool_use", "multi_collaborative"]:
            group = group[group.seed != 45]

        selected.extend(rng.sample(group.to_dict("records"), 2))

    rng.shuffle(selected)

    notebooks = []
    mapping = []

    for index, row in enumerate(selected, 1):
        identifier = f"N{index:02d}"
        folder = Path(row["folder"])

        text, images = evidence(folder)

        pictures = "".join(
            f'<img src="data:image/png;base64,{image}">'
            for image in images
        )

        notebooks.append(
            f'<article id="{identifier}" hidden>'
            f'<h2>Notebook {identifier}</h2>'
            f'<pre>{html.escape(text)}</pre>'
            f'{pictures}</article>'
        )

        mapping.append({
            "id": identifier,
            "method": row["method"],
            "seed": row["seed"],
        })

    pd.DataFrame(mapping).to_csv(
        OUT / "key_private.csv", index=False
    )

    fields = ""

    for key, title in CRITERIA.items():
        options = "".join(
            f'<option value="{i}">{i}</option>'
            for i in range(6)
        )

        fields += f"""
        <div class="criterion">
            <b>{title}</b>
            <select id="{key}">
                <option value="">-</option>
                {options}
            </select>
            <p>{RUBRIC[key]}</p>
        </div>
        """

    page = """<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>STIX Evaluation</title>

<style>
* {box-sizing:border-box}
body {
    margin:0;
    font-family:Arial,sans-serif;
    background:#f4f5f7;
    color:#253342;
}
header {
    background:#233746;
    color:white;
    padding:18px 4%;
    display:flex;
    align-items:center;
    gap:14px;
    flex-wrap:wrap;
}
header strong {margin-right:auto}
main {
    display:grid;
    grid-template-columns:minmax(0,1fr) 370px;
    gap:24px;
    padding:24px 4%;
}
section,aside {
    background:white;
    border:1px solid #ddd;
    border-radius:10px;
    padding:24px;
    min-width:0;
}
aside {
    position:sticky;
    top:16px;
    align-self:start;
    max-height:95vh;
    overflow:auto;
}
pre {
    white-space:pre-wrap;
    overflow-wrap:anywhere;
    background:#f5f7f9;
    padding:18px;
    font-size:14px;
    line-height:1.6;
}
img {
    width:100%;
    margin:15px 0;
}
button,select {
    padding:9px 15px;
    border:1px solid #ccc;
    border-radius:6px;
    background:white;
    cursor:pointer;
}
button:disabled {opacity:0.5}
select {float:right}
p {
    font-size:14px;
    color:#536475;
    line-height:1.5;
}
.criterion {
    border-top:1px solid #eee;
    padding:14px 0 5px;
}
textarea {
    width:100%;
    padding:10px;
    font-family:inherit;
}
#export {
    background:#bce8d5;
    font-weight:bold;
}
@media(max-width:900px){
    main {display:block}
    aside {position:static;max-height:none;margin-top:20px}
}
</style>
</head>

<body>
<header>
<strong>STIX | Human Evaluation</strong>
<button id="back" onclick="move(-1)">Zurueck</button>
<span id="position"></span>
<button id="next" onclick="move(1)">Weiter</button>
<span id="progress"></span>
<button id="export" onclick="download()">CSV exportieren</button>
</header>

<main>
<section>
<h2>Forschungsfrage</h2>
<p>QUESTION_HERE</p>
NOTEBOOKS_HERE
</section>

<aside>
<h2>Bewertung</h2>

<p>
0 - Fehlt vollstaendig<br>
1 - Schwerwiegende Maengel<br>
2 - Teilweise erfuellt<br>
3 - Ausreichend<br>
4 - Gut<br>
5 - Sehr gut
</p>

<p>
Bewerte nur sichtbare Ergebnisse.
Fehlende Grafiken, schriftliche Interpretationen
oder Schlussfolgerungen erhalten jeweils 0 Punkte.
</p>

FIELDS_HERE

<textarea id="notes" rows="4"
placeholder="Kurze Begruendung oder Beobachtungen"></textarea>

<p id="status">Bewertungen werden lokal gespeichert.</p>

</aside>
</main>

<script>
const cards = [...document.querySelectorAll("article")];
const fields = [...document.querySelectorAll("select")];
const notes = document.getElementById("notes");
const storageKey = "stix_human_review_v2";

let index = 0;
let scores = {};

try {
    scores = JSON.parse(localStorage.getItem(storageKey) || "{}");
} catch {}

function update() {
    const completed = cards.filter(card =>
        fields.every(field => scores[card.id]?.[field.id])
    ).length;

    document.getElementById("progress").textContent =
        completed + " / " + cards.length + " bewertet";

    document.getElementById("export").disabled =
        completed !== cards.length;
}

function save() {
    const id = cards[index].id;
    scores[id] = {};

    fields.forEach(field => {
        scores[id][field.id] = field.value;
    });

    scores[id].notes = notes.value;

    try {
        localStorage.setItem(storageKey, JSON.stringify(scores));
    } catch {
        document.getElementById("status").textContent =
            "Speicherung blockiert. Seite bis zum Export offen lassen.";
    }

    update();
}

function show() {
    cards.forEach((card, i) => card.hidden = i !== index);

    const current = scores[cards[index].id] || {};

    fields.forEach(field => {
        field.value = current[field.id] || "";
    });

    notes.value = current.notes || "";

    document.getElementById("position").textContent =
        (index + 1) + " / " + cards.length;

    document.getElementById("back").disabled = index === 0;
    document.getElementById("next").disabled =
        index === cards.length - 1;

    update();
    window.scrollTo(0, 0);
}

function move(direction) {
    save();
    index += direction;
    show();
}

function download() {
    save();

    const keys = fields.map(field => field.id);
    keys.push("notes");

    const rows = [["id", ...keys]];

    cards.forEach(card => {
        rows.push([
            card.id,
            ...keys.map(key => scores[card.id][key])
        ]);
    });

    const csv = rows.map(row =>
        row.map(value =>
            '"' + String(value).replaceAll('"', '""') + '"'
        ).join(",")
    ).join(String.fromCharCode(10));

    const blob = new Blob([csv], {type:"text/csv;charset=utf-8"});
    const link = document.createElement("a");

    link.href = URL.createObjectURL(blob);
    link.download = "human_scores.csv";
    link.click();
}

fields.forEach(field => field.addEventListener("change", save));
notes.addEventListener("input", save);

show();
</script>
</body>
</html>
"""

    page = page.replace("QUESTION_HERE", html.escape(question))
    page = page.replace("FIELDS_HERE", fields)
    page = page.replace("NOTEBOOKS_HERE", "".join(notebooks))

    (OUT / "review.html").write_text(page, encoding="utf-8")

    print(f"Created {len(selected)} anonymous evaluations.")
    print(OUT / "review.html")


def compare(path):
    human = pd.read_csv(path)
    mapping = pd.read_csv(OUT / "key_private.csv")
    judge = pd.read_csv(ROOT / "judge_v2/judge_details.csv")

    if len(human) != 16 or set(human.id) != set(mapping.id):
        raise ValueError("Expected 16 matching evaluations.")

    reference = mapping.merge(
        judge, on=["method", "seed"], validate="one_to_one"
    )

    keys = list(CRITERIA)

    a = reference.set_index("id")[keys]
    b = human.set_index("id")[keys].loc[a.index]

    if len(a) != 16:
        raise ValueError("Missing judge evaluations.")

    if not b.isin(range(6)).all().all():
        raise ValueError("Invalid human scores.")

    diff = a - b

    summary = pd.DataFrame({
        "MAE": diff.abs().mean(),
        "Bias": diff.mean(),
        "Exact_pct": diff.eq(0).mean() * 100,
        "Within_1_pct": diff.abs().le(1).mean() * 100,
    })

    summary.loc["Overall"] = summary.mean()

    correlation = (
        a.sum(axis=1).rank().corr(b.sum(axis=1).rank())
    )

    print("\n=== HUMAN VS JUDGE ===\n")
    print(summary.round(2).to_string())
    print("\nSpearman:", round(correlation, 3))

    summary.to_csv(OUT / "agreement.csv")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        compare(sys.argv[1])
    else:
        prepare()
