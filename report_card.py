"""A result file the person keeps, and an honest comparison with a later result.

The file is a readable HTML page with the scores embedded as JSON. It holds no answers, name or
age. Nothing is stored by the app: the person uploads the file again to compare.
"""
import json
import math
import re
from datetime import date
from html import escape

FORMAT, VERSION, MAX_BYTES = "ecr-lite-result", 1, 200_000
KEYS = {"ecr": ("general",), "ecr_rs": ("mother", "father", "partner", "friend")}
DIMENSIONS = ("anxiety", "avoidance")
# Standard error of a full-form English ECR score, from reports/reliability.json.
MEASUREMENT_ERROR = {"anxiety": 0.231, "avoidance": 0.209}
_BLOCK = re.compile(rf'<script type="application/json" id="{FORMAT}">(.*?)</script>', re.DOTALL)


def create(instrument, language, scores, day):
    """`scores` maps a key from KEYS to {dimension: (score, standard deviation)}."""
    return _validate({"format": FORMAT, "version": VERSION, "date": day.isoformat(), "instrument": instrument,
                      "language": language,
                      "scores": {key: {dim: [round(float(x), 3) for x in pair[dim]] for dim in DIMENSIONS}
                                 for key, pair in scores.items()}})


def _number(value, lo, hi):
    return type(value) in (int, float) and lo <= value <= hi  # also False for NaN and infinity


def _validate(card):
    try:
        date.fromisoformat(card["date"])
        valid = (card["format"] == FORMAT and card["version"] == VERSION and card["language"] in ("en", "fa")
                 and card["scores"] and set(card["scores"]) <= set(KEYS[card["instrument"]])
                 # Estimates can sit slightly outside the 1-5 scale.
                 and all(_number(pair[dim][0], 0, 6) and _number(pair[dim][1], 0, 5) and len(pair[dim]) == 2
                         for pair in card["scores"].values() for dim in DIMENSIONS))
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError("Not a complete result file.") from error
    if not valid:
        raise ValueError("Not a valid result file.")
    return card


def parse(data):
    """Read an uploaded file. Raises ValueError for anything that is not an intact result file."""
    if len(data) > MAX_BYTES:
        raise ValueError("File is too large to be a result file.")
    match = _BLOCK.search(data.decode("utf-8"))
    if not match:
        raise ValueError("No saved result in this file.")
    try:
        card = json.loads(match[1])
    except RecursionError as error:
        raise ValueError("Not a valid result file.") from error
    return _validate(card)


def compare(before, after):
    """Changes for every score both results have.

    `beyond_noise` uses the reliable-change idea: is the change larger than 1.96 standard errors of
    a difference, counting measurement error and each short form's own uncertainty? It is None
    where this project has no error estimate, for ECR-RS and for the Persian wording.
    """
    if (before["instrument"], before["language"]) != (after["instrument"], after["language"]):
        raise ValueError("The two results come from different questionnaires or languages.")
    shared = [key for key in after["scores"] if key in before["scores"]]
    if not shared:
        raise ValueError("The two results have no relationship in common.")
    has_error = after["instrument"] == "ecr" and after["language"] == "en"
    rows = []
    for key in shared:
        for dim in DIMENSIONS:
            (old, old_sd), (new, new_sd) = before["scores"][key][dim], after["scores"][key][dim]
            error = math.sqrt(2 * MEASUREMENT_ERROR[dim] ** 2 + old_sd ** 2 + new_sd ** 2)
            rows.append({"key": key, "dimension": dim, "before": old, "after": new, "change": new - old,
                         "beyond_noise": abs(new - old) > 1.96 * error if has_error else None})
    return rows


def render(card, copy):
    """HTML page. `copy` holds title, headers, row names, range template, summary and note."""
    def cell(score, sd):
        text = f"<strong>{score:.2f}</strong>"
        if sd >= 0.05:
            lo, hi = (min(max(score + sign * sd, 1), 5) for sign in (-1, 1))
            text += f"<br><small>{escape(copy['range'].format(lo=lo, hi=hi))}</small>"
        return f"<td>{text}</td>"

    header = "".join(f"<th>{escape(text)}</th>" for text in copy["headers"])
    rows = "".join(f"<tr><th>{escape(copy['rows'][key])}</th>{''.join(cell(*pair[dim]) for dim in DIMENSIONS)}</tr>"
                   for key, pair in card["scores"].items())
    summary = f"<p>{escape(copy['summary'])}</p>" if copy.get("summary") else ""
    direction = "rtl" if card["language"] == "fa" else "ltr"
    data = json.dumps(card).replace("<", "\\u003c")
    return f"""<!DOCTYPE html>
<html lang="{card['language']}" dir="{direction}">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(copy['title'])}</title>
<style>
body {{ font: 16px/1.6 system-ui, Tahoma, sans-serif; color: #222; background: #fff; max-width: 640px;
        margin: 40px auto; padding: 0 20px; }}
table {{ width: 100%; border-collapse: collapse; margin: 24px 0; }}
th, td {{ text-align: start; padding: 12px 8px; border-bottom: 1px solid #ddd; vertical-align: top; }}
small, .note {{ color: #595959; }}
</style></head>
<body><h1>{escape(copy['title'])}</h1><p dir="ltr" style="text-align: start">{card['date']}</p>
<table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table>
{summary}<p class="note">{escape(copy['note'])}</p>
<script type="application/json" id="{FORMAT}">{data}</script>
</body></html>
"""
