"""Heart disease prediction web app.

Loads best_model.joblib (saved by 03_modeling.ipynb), predicts every row of an
uploaded CSV, and returns the CSV with a HeartDisease column (Yes / No).

Run:  python app.py   then open http://127.0.0.1:5000
"""
import csv
import io
import os
import uuid
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_file

BASE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE / "best_model.joblib"))
PREVIEW_ROWS = 100
KEPT_RESULTS = 5

# --- Variables, exactly as produced by 02_cleaning.ipynb ---------------------
YES_NO = ["Yes", "No"]
CATEGORIES = {
    "Smoking": YES_NO, "AlcoholDrinking": YES_NO, "Stroke": YES_NO,
    "DiffWalking": YES_NO, "Sex": ["Male", "Female"],
    "AgeCategory": ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
                    "55-59", "60-64", "65-69", "70-74", "75-79", "80+"],
    "Race": ["White", "Black", "Other", "Multiracial", "Hispanic"],
    "Diabetic": ["Yes", "Yes (during pregnancy)", "No", "Prediabetes"],
    "PhysicalActivity": YES_NO,
    "GenHealth": ["Excellent", "Very good", "Good", "Fair", "Poor"],
    "Asthma": YES_NO, "KidneyDisease": YES_NO, "SkinCancer": YES_NO,
}
RANGES = {"BMI": (10, 80), "PhysicalHealth": (0, 30), "MentalHealth": (0, 30), "SleepTime": (1, 24)}
FEATURES = ["BMI", "Smoking", "AlcoholDrinking", "Stroke", "PhysicalHealth", "MentalHealth",
            "DiffWalking", "Sex", "AgeCategory", "Race", "Diabetic", "PhysicalActivity",
            "GenHealth", "SleepTime", "Asthma", "KidneyDisease", "SkinCancer"]

# Original survey (BRFSS) column names, for uploading the raw file directly.
RAW_COLUMNS = {
    "BMI": "_BMI5", "Smoking": "SMOKE100", "AlcoholDrinking": "_RFDRHV7", "Stroke": "CVDSTRK3",
    "PhysicalHealth": "PHYSHLTH", "MentalHealth": "MENTHLTH", "DiffWalking": "DIFFWALK",
    "Sex": "SEXVAR", "AgeCategory": "_AGEG5YR", "Race": "_RACEGR3", "Diabetic": "DIABETE4",
    "PhysicalActivity": "EXERANY2", "GenHealth": "GENHLTH", "SleepTime": "SLEPTIM1",
    "Asthma": "ASTHMA3", "KidneyDisease": "CHCKDNY2", "SkinCancer": "CHCSCNCR",
}


class InputError(Exception):
    """A problem the user can fix; its message is shown on the page."""


# --- Model -------------------------------------------------------------------
_model = {"mtime": None, "pipeline": None}


def load_model():
    """Load the model, and reload it whenever the notebook saves a new one."""
    if not MODEL_PATH.exists():
        raise InputError(f"{MODEL_PATH.name} was not found. Run 03_modeling.ipynb to the end, "
                         "then put the file next to app.py.")
    mtime = MODEL_PATH.stat().st_mtime
    if _model["mtime"] != mtime:
        try:
            _model["pipeline"] = joblib.load(MODEL_PATH)
        except Exception as exc:
            raise InputError(f"{MODEL_PATH.name} could not be loaded ({exc}). Use the same "
                             "scikit-learn version as the notebook.") from exc
        _model["mtime"] = mtime
    return _model["pipeline"]


# --- CSV reading and cleaning ------------------------------------------------
def read_csv(data):
    """Return (dataframe of text, separator, is_raw)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    if not text.strip():
        raise InputError("The file is empty.")

    first_line = text.lstrip().splitlines()[0]
    sep = max([",", ";", "\t"], key=first_line.count)
    header = [h.strip() for h in next(csv.reader([first_line], delimiter=sep))]
    duplicates = sorted({h for h in header if h and header.count(h) > 1})
    if duplicates:
        raise InputError("Duplicate columns: " + ", ".join(duplicates))

    is_raw = set(RAW_COLUMNS.values()) <= set(header)
    if not is_raw:
        missing = [c for c in FEATURES if c.lower() not in {h.lower() for h in header}]
        if missing:
            raise InputError("Missing columns: " + ", ".join(missing))

    # The raw survey file has 279 columns: read only the useful ones.
    wanted = set(RAW_COLUMNS.values()) | {"SEQNO"}
    usecols = (lambda c: c.strip() in wanted) if is_raw else None
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False,
                         usecols=usecols, index_col=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise InputError(f"This CSV could not be read: {exc}") from exc
    if df.empty:
        raise InputError("The file has column names but no rows.")
    df.columns = [c.strip() for c in df.columns]
    if not is_raw:
        proper = {c.lower(): c for c in FEATURES + ["HeartDisease"]}
        df.columns = [proper.get(c.lower(), c) for c in df.columns]
    return df, sep, is_raw


def to_number(series):
    return pd.to_numeric(series.str.strip().str.replace(",", ".", regex=False), errors="coerce")


def convert_raw(df):
    """Same conversion of the survey codes as 02_cleaning.ipynb."""
    raw = {f: to_number(df[c]) for f, c in RAW_COLUMNS.items()}
    out = pd.DataFrame(index=df.index)
    for f in FEATURES:
        if f == "BMI":
            out[f] = raw[f] / 100
        elif f in ("PhysicalHealth", "MentalHealth"):
            out[f] = raw[f].replace({88: 0, 77: np.nan, 99: np.nan})
        elif f == "SleepTime":
            out[f] = raw[f]
        elif f == "AlcoholDrinking":  # this one is coded the other way round
            out[f] = raw[f].map({1: "No", 2: "Yes"})
        else:
            out[f] = raw[f].map(dict(enumerate(CATEGORIES[f], start=1)))
    return out


def clean(df, is_raw):
    """Return (features ready for the model, note per row; empty note = valid row)."""
    source = convert_raw(df) if is_raw else df
    X = pd.DataFrame(index=df.index)
    notes = pd.Series("", index=df.index, dtype=object)
    for f in FEATURES:
        if f in RANGES:
            values = source[f] if is_raw else to_number(source[f])
            X[f] = values.where(values.between(*RANGES[f])).astype(float)
        else:
            lookup = {c.lower(): c for c in CATEGORIES[f]}
            X[f] = source[f].astype(object).map(
                lambda v: lookup.get(v.strip().lower()) if isinstance(v, str) else None)
        bad = X[f].isna()
        notes[bad] = notes[bad] + f + ", "
    notes = notes.str.removesuffix(", ")
    return X, notes.where(notes == "", "Missing or invalid: " + notes)


def predict_csv(data):
    model = load_model()
    df, sep, is_raw = read_csv(data)
    X, notes = clean(df, is_raw)
    valid = notes == ""

    prediction = pd.Series("", index=df.index, dtype=object)
    if valid.any():
        prediction[valid] = np.where(model.predict(X[valid]) == 1, "Yes", "No")

    if is_raw:
        out = X.copy()
        if "SEQNO" in df:
            out.insert(0, "SEQNO", df["SEQNO"])
    else:
        # Keep an existing answer column under another name, never overwrite it.
        out = df.rename(columns={"HeartDisease": "HeartDisease_Original"})
    out["HeartDisease"] = prediction
    if not valid.all():
        out["PredictionNote"] = notes
    return out, sep


# --- Web pages ---------------------------------------------------------------
app = Flask(__name__)
results = OrderedDict()  # last few exports, in memory only


@app.errorhandler(InputError)
def show_input_error(exc):
    return jsonify(error=str(exc)), 400


@app.get("/")
def index():
    variables = [(f, f"{RANGES[f][0]} to {RANGES[f][1]}" if f in RANGES else ", ".join(CATEGORIES[f]))
                 for f in FEATURES]
    return render_template("index.html", model_ready=MODEL_PATH.exists(),
                           model_name=MODEL_PATH.name, variables=variables)


@app.get("/sample")
def sample():
    return send_file(BASE / "sample_patients.csv", as_attachment=True)


@app.post("/predict")
def predict():
    upload = request.files.get("file")
    if not upload or not upload.filename:
        raise InputError("Choose a CSV file first.")
    out, sep = predict_csv(upload.read())

    token = uuid.uuid4().hex
    # utf-8-sig so that Excel shows accents correctly
    results[token] = (out.to_csv(index=False, sep=sep).encode("utf-8-sig"),
                      Path(upload.filename).stem + "_predictions.csv")
    while len(results) > KEPT_RESULTS:
        results.popitem(last=False)

    counts = out["HeartDisease"].value_counts()
    first = [c for c in ("HeartDisease", "PredictionNote") if c in out]
    preview = out[first + [c for c in out.columns if c not in first]].head(PREVIEW_ROWS)
    return jsonify(
        token=token, total=len(out), yes=int(counts.get("Yes", 0)), no=int(counts.get("No", 0)),
        skipped=int(counts.get("", 0)), columns=list(preview.columns),
        rows=preview.astype(object).where(preview.notna(), "").astype(str).values.tolist())


@app.get("/download/<token>")
def download(token):
    if token not in results:
        return Response("This result has expired. Import the CSV again.", 404, mimetype="text/plain")
    data, name = results[token]
    return send_file(io.BytesIO(data), mimetype="text/csv", as_attachment=True, download_name=name)


if __name__ == "__main__":
    try:
        load_model()  # load now so that the first prediction is fast
    except InputError as exc:
        print("WARNING:", exc)
    # 127.0.0.1: only this computer can reach the app, patient data stays here.
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))
