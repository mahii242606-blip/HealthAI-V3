from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
if not Path("diabetes_model.pkl").exists() or not Path("background_data.csv").exists():
    raise SystemExit("Missing model files. Run python train_model.py first, or copy both original model files here.")
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr
import joblib

model = joblib.load("diabetes_model.pkl")

print("SHAP imported successfully!")
print("Model loaded successfully!")
print("SHAP version:", shap.__version__)
feature_names = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

background_data = pd.read_csv("background_data.csv")

def model_probability(data):

    data = pd.DataFrame(
        data,
        columns=feature_names
    )

    return model.predict_proba(data)[:, 1]

explainer = shap.Explainer(
    model_probability,
    background_data,
    algorithm="permutation"
)

print("SHAP explainer created successfully!")
def generate_early_warning(prediction):

    if prediction == 1:

        return """
MODEL ALERT: Positive Classification

The model classified this fictional sample
as belonging to the positive class.

Educational recommendations:

1. Learn about diabetes screening.
2. Understand the importance of regular
   health checkups.
3. Discuss health concerns with a qualified
   healthcare professional.
4. Do not start or change medication based
   on this application.

This is not a medical diagnosis.
"""

    else:

        return """
MODEL INFORMATION: Negative Classification

The model classified this fictional sample
as belonging to the negative class.

Educational recommendations:

1. Learn about balanced nutrition.
2. Understand the benefits of regular
   physical activity.
3. Follow appropriate health screening
   recommendations.
4. Consult a healthcare professional
   if you have health concerns.

A negative prediction does not rule
out diabetes.
"""

print("Early warning system created!")

def generate_explanation(values):

    indices = np.argsort(
        np.abs(values)
    )[::-1][:3]

    explanation = (
        "Top 3 model contributions:\n\n"
    )

    for rank, i in enumerate(indices, 1):

        feature = feature_names[i]

        contribution = values[i]

        if contribution > 0:
            direction = "increased"
        elif contribution < 0:
            direction = "decreased"
        else:
            direction = "did not change"

        explanation += (
            f"{rank}. {feature}: "
            f"{direction} the model score "
            f"(SHAP: {contribution:+.4f}).\n\n"
        )

    explanation += (
        "These contributions explain model "
        "behavior, not medical causation."
    )

    return explanation

print("Explanation function created!")


def advanced_prediction(
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    pedigree,
    age
):

    values = [
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        pedigree,
        age
    ]

    if any(v is None for v in values):

        return (
            "Please enter all values.",
            "",
            "",
            "",
            None,
            None
        )

    if (
        not np.isfinite(values).all()
        or pregnancies < 0
        or pregnancies % 1 != 0
        or age < 21
        or age > 81
        or age % 1 != 0
        or any(v <= 0 for v in values[1:7])
    ):

        return (
            "Invalid input values.",
            "",
            "",
            "",
            None,
            None
        )

    input_data = pd.DataFrame(
        [values],
        columns=feature_names
    )

    prediction = model.predict(
        input_data
    )[0]

    probability = model.predict_proba(
        input_data
    )[0][1]

    if prediction == 1:
        result = "Positive Model Classification"
    else:
        result = "Negative Model Classification"

    score = f"{probability * 100:.2f}%"

    warning = generate_early_warning(
        prediction
    )

    probability_chart = (
        create_probability_chart(probability)
    )

    shap_chart, shap_values = (
        create_shap_chart(input_data)
    )

    explanation = generate_explanation(
        shap_values
    )

    return (
        result,
        score,
        explanation,
        warning,
        probability_chart,
        shap_chart
    )

print("Advanced prediction function created!")


import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from datetime import datetime, timezone
import tempfile
import os

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4

print("Dashboard libraries imported successfully!")

history_columns = [
    "ID",
    "Date and Time (UTC)",
    "Classification",
    "Model Score (%)"
]

def add_to_history(history, classification, score):

    history = list(history or [])

    record = {
        "ID": len(history) + 1,

        "Date and Time (UTC)": datetime.now(
            timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S"),

        "Classification": classification,

        "Model Score (%)": float(
            score.replace("%", "")
        )
    }

    history.append(record)

    return history

print("Prediction history function created!")

def get_history_table(history):

    return pd.DataFrame(
        history or [],
        columns=history_columns
    )

print("History table function created!")

def calculate_statistics(history):

    df_history = get_history_table(history)

    total = len(df_history)

    if total == 0:
        return 0, 0, 0, "N/A"

    positive = (
        df_history["Classification"]
        == "Positive Model Classification"
    ).sum()

    negative = (
        df_history["Classification"]
        == "Negative Model Classification"
    ).sum()

    average_score = df_history[
        "Model Score (%)"
    ].mean()

    return (
        total,
        int(positive),
        int(negative),
        f"{average_score:.2f}%"
    )

print("Statistics function created!")

def generate_csv_report(history):

    if not history:
        return None

    df_history = get_history_table(history)

    folder = tempfile.mkdtemp()

    file_path = os.path.join(
        folder,
        "prediction_history.csv"
    )

    df_history.to_csv(
        file_path,
        index=False
    )

    return file_path

print("CSV report function created!")


def generate_pdf_report(history):

    if not history:
        return None

    folder = tempfile.mkdtemp()

    file_path = os.path.join(
        folder,
        "AI_Health_Prediction_Report.pdf"
    )

    doc = SimpleDocTemplate(
        file_path,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    elements = []

    # Report title
    elements.append(
        Paragraph(
            "AI Health Risk Prediction",
            styles["Title"]
        )
    )

    elements.append(
        Paragraph(
            "Machine Learning Analytics Report",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            "Generated: " +
            datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            ),
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 20))

    # Prediction summary
    total, positive, negative, average = (
        calculate_statistics(history)
    )

    elements.append(
        Paragraph(
            "1. Prediction Summary",
            styles["Heading2"]
        )
    )

    summary_data = [
        ["Metric", "Value"],
        ["Total Predictions", str(total)],
        ["Positive Classifications", str(positive)],
        ["Negative Classifications", str(negative)],
        ["Average Model Score", average]
    ]

    summary_table = Table(
        summary_data,
        colWidths=[300, 150],
        repeatRows=1
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#1E3A8A")),

        ("TEXTCOLOR", (0, 0), (-1, 0),
         colors.white),

        ("FONTNAME", (0, 0), (-1, 0),
         "Helvetica-Bold"),

        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),

        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.whitesmoke, colors.white]),

        ("GRID", (0, 0), (-1, -1),
         0.5, colors.lightgrey)
    ]))

    elements.append(summary_table)
    elements.append(Spacer(1, 20))

    # Prediction history
    elements.append(
        Paragraph(
            "2. Prediction History",
            styles["Heading2"]
        )
    )

    table_data = [
        ["ID", "Date / Time (UTC)",
         "Classification", "Score"]
    ]

    for record in history:

        classification = (
            "Positive"
            if record["Classification"]
            == "Positive Model Classification"
            else "Negative"
        )

        table_data.append([
            str(record["ID"]),
            record["Date and Time (UTC)"],
            classification,
            f'{record["Model Score (%)"]:.2f}%'
        ])

    history_table = Table(
        table_data,
        colWidths=[35, 165, 150, 100],
        repeatRows=1
    )

    history_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#1E3A8A")),

        ("TEXTCOLOR", (0, 0), (-1, 0),
         colors.white),

        ("FONTNAME", (0, 0), (-1, 0),
         "Helvetica-Bold"),

        ("FONTSIZE", (0, 0), (-1, -1), 9),

        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),

        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.whitesmoke, colors.white]),

        ("GRID", (0, 0), (-1, -1),
         0.5, colors.lightgrey)
    ]))

    elements.append(history_table)
    elements.append(Spacer(1, 20))

    # Disclaimer
    elements.append(
        Paragraph(
            "3. Important Disclaimer",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            "This report is generated by an "
            "educational Machine Learning prototype. "
            "It is intended for fictional sample data "
            "only. Model scores are not clinically "
            "validated estimates of personal diabetes "
            "risk. The model was trained on a historical "
            "dataset of adult women of Pima Indian "
            "heritage. This report does not provide "
            "medical advice or diagnosis.",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "Developed using Python, Machine Learning, "
            "SHAP and Gradio.",
            styles["Italic"]
        )
    )

    doc.build(elements)

    return file_path

print("PDF report function created successfully!")


def update_dashboard(history):

    total, positive, negative, average = (
        calculate_statistics(history)
    )

    return (
        total,
        positive,
        negative,
        average,
        get_history_table(history),
        create_distribution_chart(history),
        create_history_chart(history)
    )

print("Dashboard update function created!")

def prediction_with_history(
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    pedigree,
    age,
    history
):

    results = advanced_prediction(
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        pedigree,
        age
    )

    classification = results[0]
    score = results[1]

    if classification in [
        "Positive Model Classification",
        "Negative Model Classification"
    ]:

        history = add_to_history(
            history,
            classification,
            score
        )

    dashboard = update_dashboard(history)

    return (
        *results,
        history,
        *dashboard,
        None,
        None
    )

print("Final prediction function created!")

def clear_history():

    history = []

    return (
        history,
        *update_dashboard(history),
        None,
        None
    )

print("Clear history function created!")

# HealthAI V2 — run after original backend cells
import gradio as gr
import plotly.graph_objects as go

def style_chart(fig, title):
    fig.update_layout(template="plotly_dark", title=title, paper_bgcolor="#111e33", plot_bgcolor="#0b1426", font_color="#e0f2fe", margin=dict(l=25,r=25,t=55,b=35), autosize=True)
    return fig

def create_probability_chart(probability):
    return style_chart(go.Figure(go.Bar(x=["Negative class", "Positive class"], y=[(1-probability)*100, probability*100], marker_color=["#008cff", "#00e5ff"])).update_yaxes(title="Model score (%)", range=[0,100]), "Class model scores")

def create_shap_chart(input_data):
    explanation = explainer(input_data, max_evals=85)
    values = explanation.values[0]
    indices = np.argsort(np.abs(values))
    fig = go.Figure(go.Bar(y=[feature_names[i] for i in indices], x=values[indices], orientation="h", marker_color=["#ff647c" if v>0 else "#00e5ff" for v in values[indices]]))
    fig.update_xaxes(title="SHAP contribution to model score")
    return style_chart(fig, "Explainable AI — feature contributions"), values

def create_distribution_chart(history):
    total, positive, negative, average = calculate_statistics(history)
    fig = go.Figure(go.Bar(x=["Positive", "Negative"], y=[positive, negative], marker_color=["#ff647c", "#00e5ff"]))
    return style_chart(fig, "Classification distribution")

def create_history_chart(history):
    df = get_history_table(history)
    fig = go.Figure(go.Scatter(x=df["ID"].tolist(), y=df["Model Score (%)"].tolist(), mode="lines+markers", line=dict(color="#00e5ff")))
    fig.update_yaxes(range=[0,100], title="Model score (%)")
    return style_chart(fig, "Fictional sample prediction history")

HEALTH_CSS = 'body,.gradio-container{background:#050b14!important;color:#f1f5f9!important} .gradio-container{max-width:1500px!important;--body-background-fill:#050b14;--block-background-fill:#111e33;--body-text-color:#f1f5f9;--block-label-text-color:#b7d6ef;--input-background-fill:#0b1426;--input-border-color:#28435d;--button-primary-background-fill:#007db7;--button-primary-text-color:white} .hero{padding:42px 28px;border:1px solid #24506c;border-radius:24px;background:radial-gradient(ellipse at 85% 20%,#07546b 0%,transparent 55%),#0b1426;animation:glow 5s ease-in-out infinite alternate} @keyframes glow{to{box-shadow:0 0 28px #00e5ff35}} .hero h1{font-size:clamp(28px,5vw,56px);color:#00e5ff;margin:12px 0}.hero p{color:#b7d6ef;max-width:700px}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:20px 0}.tiles div,.panel{background:#111e33;border:1px solid #24445e;border-radius:16px;padding:16px}.tiles strong{color:#00e5ff}.nav-panel{background:#0b1426;border:1px solid #24445e;border-radius:16px;padding:12px;align-self:start}.nav-panel button{margin:4px 0;text-align:left}.stat-card{border:1px solid #24506c!important;border-radius:16px!important;padding:10px!important} @media(max-width:700px){.hero{padding:22px 15px}.nav-panel{width:100%!important}.tiles{grid-template-columns:1fr 1fr}} @media(prefers-reduced-motion:reduce){.hero{animation:none}}'
HEALTH_CSS += '\n.hrp-dev {padding:clamp(20px,4vw,45px);border:1px solid #24506c;border-radius:26px;background:radial-gradient(ellipse at 10% 15%,#12465b 0%,transparent 55%),#0b1426;color:#e2e8f0;}\n.hrp-dev .dev-eyebrow {color:#22d3ee;font-size:12px;letter-spacing:3px;font-weight:700;margin:0 0 12px;}\n.hrp-dev .dev-heading {font-size:clamp(26px,3vw,40px);color:#f1f5f9;margin:0 0 28px;}\n.hrp-dev .dev-card {display:grid;grid-template-columns:170px minmax(0,1fr);gap:40px;align-items:center;padding:clamp(18px,3vw,36px);border:1px solid #28536b;border-radius:22px;background:linear-gradient(135deg,#14283b,#101a2c);}\n.hrp-dev .dev-avatar {width:150px;height:150px;border-radius:50%;display:grid;place-items:center;margin:auto;background:linear-gradient(135deg,#0891b2,#172554);border:2px solid #22d3ee;box-shadow:0 0 35px #22d3ee35;color:white;font-size:48px;font-weight:800;}\n.hrp-dev .dev-name {font-size:clamp(24px,3vw,36px);line-height:1.2;color:#67e8f9;margin:0 0 10px;overflow-wrap:anywhere;}\n.hrp-dev .dev-role {color:#a5f3fc;font-weight:600;margin:0 0 16px;}\n.hrp-dev .dev-bio {color:#b7cde0;line-height:1.8;margin:0 0 20px;}\n.hrp-dev .dev-tags {display:flex;flex-wrap:wrap;gap:8px;margin:0 0 24px;}\n.hrp-dev .dev-tags span {border:1px solid #28536b;background:#0b2030;color:#a5f3fc;border-radius:999px;padding:7px 12px;font-size:12px;}\n.hrp-dev a.dev-github {display:inline-flex;align-items:center;justify-content:center;gap:10px;border:1px solid #22d3ee;border-radius:12px;padding:14px 26px;color:#22d3ee!important;text-decoration:none!important;font-weight:700;transition:background .2s,transform .2s,box-shadow .2s;}\n.hrp-dev a.dev-github:hover,.hrp-dev a.dev-github:focus-visible {background:#22d3ee;color:#071521!important;box-shadow:0 0 24px #22d3ee55;transform:translateY(-3px);}\n@media(max-width:900px){.hrp-dev .dev-card{grid-template-columns:1fr;gap:24px;text-align:center}.hrp-dev .dev-tags{justify-content:center}}\n@media(prefers-reduced-motion:reduce){.hrp-dev a.dev-github{transition:none;transform:none!important}}\n'

HEALTH_CSS += """ .nav-panel button{background:#101e32!important;color:#c8e9ff!important;border:1px solid #25465e!important;border-radius:10px!important;transition:background .2s,transform .2s} .nav-panel button:hover{background:#16435b!important;transform:translateX(2px)} .gradio-container .primary{background:linear-gradient(100deg,#0079c9,#009eac)!important} .gradio-container input{color:#eaf8ff!important} .nav-panel{position:sticky;top:12px} @media(max-width:700px){.nav-panel{position:static}} """

HEALTH_CSS += """
#health-layout {align-items: stretch !important;}
#health-layout .nav-panel {align-self: stretch !important; position: relative !important; top: auto !important; min-height: 82vh; border-radius:24px !important; padding:20px 14px !important; background:linear-gradient(160deg,#102239,#080f1e) !important; border:1px solid #24506c !important; box-shadow:0 0 24px #00e5ff12; gap:12px !important;}
#health-layout .nav-panel button {min-height:52px; text-align:left !important; justify-content:flex-start !important; padding:12px !important; border-radius:12px !important;}
#health-layout .nav-panel .sidebar-footer {margin-top:auto !important;}
@media(max-width:800px){#health-layout .nav-panel{min-height:0; width:100% !important; padding:14px !important;} #health-layout .nav-panel .sidebar-footer{margin-top:12px !important;}}
@media(prefers-reduced-motion:reduce){#health-layout .nav-panel button{transition:none !important;}}
"""

HEALTH_CSS += """
.hrp-dev .dev-contact {margin-top:12px;}
.hrp-dev a.dev-email {max-width:100%;box-sizing:border-box;overflow-wrap:anywhere;flex-wrap:wrap;}
"""

with gr.Blocks(
    title="AI Health Risk Prediction System"
) as final_app:

    history_state = gr.State(value=[])

    with gr.Row(elem_id="health-layout"):
        with gr.Column(scale=1, min_width=210, elem_classes=["nav-panel"]):
            gr.HTML(' <div style="padding:8px 2px 16px"><div style="color:#22d3ee;font-size:24px;font-weight:750">✚ HealthAI</div><div style="color:#94a3b8;font-size:11px;letter-spacing:1.6px;margin-top:8px">AI COMMAND CENTER</div></div>')
            home_nav = gr.Button("⌂  Home")
            pred_nav = gr.Button("✚  Risk Prediction & AI Insights")
            analytics_nav = gr.Button("▥  Analytics Dashboard")
            reports_nav = gr.Button("▤  History & Reports")
            dev_nav = gr.Button("◉  Meet the Developer")
            gr.HTML('''<div style="border-top:1px solid #24506c;padding:18px 4px 6px;color:#94a3b8;font-size:12px"><div style="color:#67e8f9;font-weight:600">EDUCATIONAL ML SYSTEM</div><p>Developed by</p><a style="color:#22d3ee" href="https://github.com/mahii242606-blip" target="_blank" rel="noopener noreferrer">Mahendra Mamillapalli</a></div>''', elem_classes=["sidebar-footer"])
        with gr.Column(scale=5, min_width=280):
            with gr.Column(visible=False) as home_page:
                gr.HTML("""<section class="hero"><small>HEALTHAI / EDUCATIONAL ML SYSTEM</small><h1>Intelligent Health Risk Prediction</h1><p>Explore diabetes classification, explainable AI and session analytics using fictional sample data.</p><div class="tiles"><div><strong>ML</strong><p>Classification</p></div><div><strong>SHAP</strong><p>Model insights</p></div><div><strong>Analytics</strong><p>Session history</p></div><div><strong>Reports</strong><p>PDF and CSV</p></div></div></section>""")
                launch_button = gr.Button("Launch Dashboard", variant="primary")
            # =====================================
            # TAB 1: AI PREDICTION
            # =====================================

            with gr.Column(visible=True) as pred_page:

                with gr.Row():

                    with gr.Column(scale=1):

                        gr.Markdown("## Health Information")

                        pregnancies = gr.Number(
                            label="Pregnancies",
                            value=2,
                            minimum=0,
                            precision=0
                        )

                        glucose = gr.Number(
                            label="Glucose (mg/dL)",
                            value=145,
                            minimum=1
                        )

                        blood_pressure = gr.Number(
                            label="Diastolic BP (mmHg)",
                            value=80,
                            minimum=1
                        )

                        skin_thickness = gr.Number(
                            label="Skin Thickness (mm)",
                            value=30,
                            minimum=1
                        )

                        insulin = gr.Number(
                            label="Insulin (µU/mL)",
                            value=120,
                            minimum=1
                        )

                        bmi = gr.Number(
                            label="BMI",
                            value=32.5,
                            minimum=1
                        )

                        pedigree = gr.Number(
                            label="Diabetes Pedigree Function",
                            value=0.5,
                            minimum=0.01
                        )

                        age = gr.Slider(
                            minimum=21,
                            maximum=81,
                            value=45,
                            step=1,
                            label="Age"
                        )

                        predict_button = gr.Button(
                            "🔍 Predict & Explain",
                            variant="primary"
                        )

                    with gr.Column(scale=2):

                        gr.Markdown("## Prediction Results")

                        prediction_output = gr.Textbox(
                            label="Model Classification",
                            interactive=False
                        )

                        score_output = gr.Textbox(
                            label="Positive Class Model Score",
                            interactive=False
                        )

                        with gr.Tabs():

                            with gr.Tab("Prediction Chart"):

                                probability_plot = gr.Plot()

                            with gr.Tab("Explainable AI"):

                                shap_plot = gr.Plot()

                                explanation_output = gr.Textbox(
                                    label="AI Explanation",
                                    lines=9,
                                    interactive=False
                                )

                            with gr.Tab("Early Warning"):

                                warning_output = gr.Textbox(
                                    label="Educational Information",
                                    lines=15,
                                    interactive=False
                                )

                input_components = [
                    pregnancies,
                    glucose,
                    blood_pressure,
                    skin_thickness,
                    insulin,
                    bmi,
                    pedigree,
                    age
                ]

                prediction_outputs = [
                    prediction_output,
                    score_output,
                    explanation_output,
                    warning_output,
                    probability_plot,
                    shap_plot
                ]

                gr.Examples(
                    examples=[
                        [1, 85, 66, 29, 90, 26.6, 0.35, 31],
                        [2, 145, 80, 30, 120, 32.5, 0.5, 45],
                        [4, 183, 90, 35, 180, 38.5, 0.85, 55]
                    ],
                    inputs=input_components,
                    label="Fictional Sample Test Cases"
                )

                gr.ClearButton(
                    components=(
                        input_components + prediction_outputs
                    ),
                    value="Clear Prediction Form"
                )

            # =====================================
            # TAB 2: ANALYTICS DASHBOARD
            # =====================================

            with gr.Column(visible=False) as analytics_page:

                gr.Markdown("## Prediction Statistics")

                with gr.Row():

                    total_output = gr.Number(
                        label="Total Predictions",
                        value=0,
                        interactive=False
                    )

                    positive_output = gr.Number(
                        label="Positive Classifications",
                        value=0,
                        interactive=False
                    )

                    negative_output = gr.Number(
                        label="Negative Classifications",
                        value=0,
                        interactive=False
                    )

                    average_output = gr.Textbox(
                        label="Average Model Score",
                        value="N/A",
                        interactive=False
                    )

                with gr.Row():

                    distribution_plot = gr.Plot(
                        label="Prediction Distribution"
                    )

                    history_plot = gr.Plot(
                        label="Model Score History"
                    )

                gr.Markdown("""
                These statistics summarize fictional
                demonstration predictions. They do not
                represent disease prevalence or changes
                in a person's health.
                """)

            # =====================================
            # TAB 3: HISTORY AND REPORTS
            # =====================================

            with gr.Column(visible=False) as reports_page:

                gr.Markdown("## Prediction History")

                history_table = gr.Dataframe(
                    value=get_history_table([]),
                    headers=history_columns,
                    interactive=False
                )

                gr.Markdown("## Download Reports")

                with gr.Row():

                    csv_button = gr.Button(
                        "📥 Generate CSV Report"
                    )

                    pdf_button = gr.Button(
                        "📄 Generate PDF Report",
                        variant="primary"
                    )

                with gr.Row():

                    csv_file = gr.File(
                        label="Download CSV Report",
                        interactive=False
                    )

                    pdf_file = gr.File(
                        label="Download PDF Report",
                        interactive=False
                    )

                clear_history_button = gr.Button(
                    "🗑️ Clear Prediction History",
                    variant="stop"
                )

            with gr.Column(visible=False) as dev_page:
                gr.HTML('<section class="hrp-dev">\n    <p class="dev-eyebrow">BEHIND THE INNOVATION</p>\n    <h2 class="dev-heading">Meet the Developer</h2>\n    <div class="dev-card">\n        <div class="dev-avatar" aria-label="Mahendra Mamillapalli initials">MM</div>\n        <div>\n            <h3 class="dev-name">Mahendra Mamillapalli</h3>\n            <p class="dev-role">AI&amp;DS Student | Aspiring AI Engineer</p>\n            <p class="dev-bio">B.Tech in Artificial Intelligence and Data Science at Geethanjali Institute of Science and Technology, Nellore, Andhra Pradesh.</p><p class="dev-bio">Passionate about developing intelligent applications using artificial intelligence, machine learning, generative AI and modern web technologies.</p>\n            <div class="dev-tags"><span>Python</span><span>Machine Learning</span><span>Generative AI</span><span>Data Science</span><span>Web Development</span></div>\n            <a class="dev-github" href="https://github.com/mahii242606-blip" target="_blank" rel="noopener noreferrer"><svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 .297C5.37.297 0 5.67 0 12.297c0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.043-1.61-4.043-1.61-.546-1.387-1.333-1.756-1.333-1.756-1.09-.745.083-.73.083-.73 1.205.085 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.418-1.305.762-1.605-2.665-.3-5.466-1.334-5.466-5.931 0-1.31.468-2.38 1.236-3.22-.124-.303-.536-1.524.117-3.176 0 0 1.008-.322 3.301 1.23a11.5 11.5 0 0 1 3.003-.404c1.02.005 2.045.138 3.003.404 2.291-1.552 3.297-1.23 3.297-1.23.655 1.652.243 2.873.119 3.176.77.84 1.235 1.91 1.235 3.22 0 4.609-2.805 5.628-5.479 5.921.43.372.823 1.102.823 2.222 0 1.606-.014 2.898-.014 3.293 0 .322.216.694.825.576C20.565 22.092 24 17.6 24 12.297 24 5.67 18.627.297 12 .297z"/></svg>View GitHub Profile ↗</a>\n            <div class="dev-contact"><a class="dev-github dev-email" href="https://mail.google.com/mail/?view=cm&amp;fs=1&amp;to=mahii242606%40gmail.com" target="_blank" rel="noopener noreferrer"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="m3 7 9 6 9-6"/></svg>Contact Me</a></div>\n        </div>\n    </div>\n</section>')
    pages = [home_page, pred_page, analytics_page, reports_page, dev_page]
    def navigate(index):
        return [gr.update(visible=i == index) for i in range(len(pages))]
    def nav_handler(index):
        def handler():
            return navigate(index)
        return handler
    for index, button in enumerate([home_nav, pred_nav, analytics_nav, reports_nav, dev_nav]):
        button.click(nav_handler(index), inputs=[], outputs=pages, queue=False)
    launch_button.click(lambda: navigate(1), inputs=[], outputs=pages, queue=False)

    # =====================================
    # CONNECT COMPONENTS TO FUNCTIONS
    # =====================================

    dashboard_outputs = [
        total_output,
        positive_output,
        negative_output,
        average_output,
        history_table,
        distribution_plot,
        history_plot
    ]

    predict_button.click(
        fn=prediction_with_history,

        inputs=input_components + [
            history_state
        ],

        outputs=prediction_outputs + [
            history_state
        ] + dashboard_outputs + [
            csv_file,
            pdf_file
        ],

        concurrency_id="session_operations",
        concurrency_limit=1
    )

    csv_button.click(
        fn=generate_csv_report,
        inputs=[history_state],
        outputs=[csv_file],
        concurrency_id="session_operations"
    )

    pdf_button.click(
        fn=generate_pdf_report,
        inputs=[history_state],
        outputs=[pdf_file],
        concurrency_id="session_operations"
    )

    clear_history_button.click(
        fn=clear_history,

        inputs=None,

        outputs=[
            history_state
        ] + dashboard_outputs + [
            csv_file,
            pdf_file
        ],

        concurrency_id="session_operations"
    )

    gr.HTML("""
    <section style="background:linear-gradient(135deg,#101c2c,#0b1423);border:1px solid #24506c;border-radius:18px;padding:24px;margin:20px 0;color:#cbd5e1;box-shadow:0 0 25px #00e5ff0d">
      <div style="display:flex;align-items:center;gap:15px;flex-wrap:wrap">
        <div style="background:#123344;border-radius:12px;padding:14px;font-size:28px">🛡️</div>
        <div style="flex:1;min-width:180px">
          <h2 style="color:#22d3ee;margin:0;font-size:23px">Responsible AI &amp; Safety</h2>
          <p style="color:#94a3b8;font-size:11px;letter-spacing:2px;margin:6px 0">HEALTH RISK PREDICTION</p>
        </div>
        <span style="color:#67e8f9;border:1px solid #164e63;border-radius:20px;padding:7px 14px;font-size:12px">EDUCATIONAL USE</span>
      </div>
      <p style="color:#cbd5e1;line-height:1.8;margin:18px 0">An educational machine learning prototype for diabetes classification and explainable AI. Model scores are not clinically validated personal risk estimates. Not for medical diagnosis or treatment. Use fictional data only; do not enter personal medical information.</p>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:20px 0">
        <div style="background:#0b1423;border:1px solid #233449;padding:16px;border-radius:12px;text-align:center;color:#67e8f9">🧠 Explainable AI</div>
        <div style="background:#0b1423;border:1px solid #233449;padding:16px;border-radius:12px;text-align:center;color:#67e8f9">🔒 Data Privacy Awareness</div>
        <div style="background:#0b1423;border:1px solid #233449;padding:16px;border-radius:12px;text-align:center;color:#67e8f9">📚 Research &amp; Learning</div>
      </div>
    </section>
    """)
    with gr.Accordion("Model Limitations & Disclaimer", open=False):
        gr.Markdown("""
        - Trained on a historical diabetes dataset of adult women of Pima Indian heritage; results may not generalize to other populations.
        - Model scores are not clinically validated estimates of personal diabetes risk.
        - SHAP explains model behavior, not medical causation.
        - Use fictional data only. Do not enter personal medical information.
        - Prediction history is temporary and may be lost when the session or runtime ends.
        - This application does not replace professional medical advice or diagnosis.
        """)
    gr.HTML("""
    <footer style="text-align:center;padding:24px 12px;color:#94a3b8;font-size:13px;border-top:1px solid #233449;margin-top:16px">
      Designed &amp; Developed by <a href="https://github.com/mahii242606-blip" target="_blank" rel="noopener noreferrer" style="color:#22d3ee;text-decoration:none;font-weight:600">Mahendra Mamillapalli</a>
      <p style="color:#94a3b8;font-size:12px;margin:8px 0">Health Risk Prediction | AI &amp; Machine Learning</p>
      <p style="color:#94a3b8;font-size:11px">Python · Machine Learning · SHAP · Plotly · Matplotlib · ReportLab · Gradio</p>
    </footer>
    """)

print("Final Gradio application created successfully!")

if __name__ == "__main__":
    final_app.queue()

    final_app.launch(
        server_name=os.getenv("HOST", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        share=False,
        inbrowser=True,
        css=HEALTH_CSS,
        theme=gr.themes.Base()
    )