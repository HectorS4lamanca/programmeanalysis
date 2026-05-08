"""
STTHK2133 Modeling & Simulation
Section B – Part II: Discrete Choice Model (Multinomial Logit)
Case Study: Aiman's University Programme Selection
Apple-aesthetic redesign — all model logic preserved exactly.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Programme Analysis",
    layout="wide",
)

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>

:root {
    --apple-white:    #ffffff;
    --apple-offwhite: #f5f5f7;
    --apple-light:    #e8e8ed;
    --apple-mid:      #d2d2d7;
    --apple-muted:    #86868b;
    --apple-dark:     #1d1d1f;
    --apple-blue:     #0071e3;
    --shadow-card:    0 4px 32px rgba(0,0,0,0.08), 0 1px 4px rgba(0,0,0,0.04);
    --radius-card:    20px;
}

html, body, [class*="css"] {
    font-family: -apple-system, 'Inter', 'Helvetica Neue', Helvetica, Arial, sans-serif !important;
    color: var(--apple-dark) !important;
}

.stApp { background-color: var(--apple-offwhite) !important; }
.block-container { padding: 2.5rem 3rem 5rem 3rem !important; max-width: 1080px; }

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: var(--apple-white) !important;
    border-right: 1px solid var(--apple-light) !important;
}
[data-testid="stSidebar"] .stTextInput input {
    border-radius: 10px !important;
    border: 1px solid var(--apple-mid) !important;
    font-size: 0.93rem !important;
    background: var(--apple-offwhite) !important;
}
[data-testid="stSidebar"] section[data-testid="stExpander"] {
    border: 1px solid var(--apple-light) !important;
    border-radius: 12px !important;
    overflow: hidden;
    margin-bottom: 0.4rem;
    background: var(--apple-offwhite) !important;
    box-shadow: none !important;
}
[data-testid="stSidebar"] section[data-testid="stExpander"] summary {
    font-size: 0.83rem !important;
    font-weight: 600 !important;
    color: var(--apple-dark) !important;
}
[data-testid="stSidebar"] .stDataFrame {
    border-radius: 10px !important;
    overflow: hidden;
    border: 1px solid var(--apple-light) !important;
}

/* Dividers */
hr { border:none !important; border-top:1px solid var(--apple-light) !important; margin: 2rem 0 !important; }

/* Metric */
[data-testid="stMetric"] {
    background: var(--apple-white) !important;
    border-radius: var(--radius-card) !important;
    padding: 1.4rem !important;
    box-shadow: var(--shadow-card) !important;
    border: 1px solid var(--apple-light) !important;
}
[data-testid="stMetricLabel"] { font-size:0.72rem !important; color:var(--apple-muted) !important; text-transform:uppercase !important; letter-spacing:0.05em !important; }
[data-testid="stMetricValue"] { font-size:2rem !important; font-weight:700 !important; color:var(--apple-blue) !important; }
[data-testid="stMetricDelta"] { font-size:0.82rem !important; color:var(--apple-muted) !important; }

/* DataFrames */
[data-testid="stDataFrame"] {
    border-radius: 16px !important;
    overflow: hidden !important;
    border: 1px solid var(--apple-light) !important;
    box-shadow: var(--shadow-card) !important;
}

/* Main expanders */
section[data-testid="stExpander"] {
    background: var(--apple-white) !important;
    border-radius: 16px !important;
    border: 1px solid var(--apple-light) !important;
    box-shadow: var(--shadow-card) !important;
    margin-bottom: 0.75rem !important;
}
section[data-testid="stExpander"] summary {
    font-size: 0.93rem !important;
    font-weight: 600 !important;
    color: var(--apple-dark) !important;
    padding: 0.9rem 1.1rem !important;
}

.stCaption { color: var(--apple-muted) !important; font-size: 0.78rem !important; }
h2, h3 { font-weight: 700 !important; letter-spacing: -0.02em !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
PROGRAMMES = [
    "Pure Sciences",
    "Applied Sciences",
    "Engineering",
    "Accounting",
    "Management",
    "Arts",
]

FACTORS = ["Interest", "Exam Results", "Career Prospects", "Location", "Fees", "Explore"]

WEIGHTS = {
    "Interest":         0.30,
    "Exam Results":     0.20,
    "Career Prospects": 0.25,
    "Location":         0.10,
    "Fees":             0.10,
    "Explore":          0.05,
}

DEFAULT_SCORES = {
    "Pure Sciences":   [5, 5, 3, 3, 4, 2],
    "Applied Sciences":[4, 5, 4, 3, 3, 3],
    "Engineering":     [4, 5, 5, 2, 5, 2],
    "Accounting":      [3, 4, 4, 4, 4, 2],
    "Management":      [3, 3, 3, 5, 3, 3],
    "Arts":            [2, 3, 2, 4, 2, 4],
}


# ─────────────────────────────────────────────
# CORE MODEL FUNCTIONS
# ─────────────────────────────────────────────
def compute_utility(scores: dict, weights: dict) -> dict:
    """
    Compute weighted utility for each programme.
    U(i) = Σ w_j * x_ij
    """
    utilities = {}
    for prog, score_list in scores.items():
        u = sum(weights[f] * s for f, s in zip(FACTORS, score_list))
        utilities[prog] = round(u, 4)
    return utilities


def softmax(utilities: dict) -> dict:
    """
    Multinomial Logit (Softmax) transformation.
    P(i) = exp(U_i) / Σ exp(U_j)
    """
    vals = np.array(list(utilities.values()))
    exp_vals = np.exp(vals - np.max(vals))   # numerical stability
    probs = exp_vals / exp_vals.sum()
    return {prog: round(float(p), 4) for prog, p in zip(utilities.keys(), probs)}


def predict_choice(probabilities: dict) -> str:
    return max(probabilities, key=probabilities.get)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:1.2rem 0 0.25rem 0;'>
        <div style='font-size:1.2rem;font-weight:700;color:#1d1d1f;letter-spacing:-0.03em;'>
            Programme Selector
        </div>
        <div style='font-size:0.72rem;color:#86868b;margin-top:3px;letter-spacing:0.02em;'>
            STTHK2133 · Modeling & Simulation
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    student_name = st.text_input("Student Name", value="Aiman")

    st.markdown("""
    <div style='font-size:0.68rem;color:#86868b;letter-spacing:0.07em;text-transform:uppercase;
                font-weight:600;margin:1.1rem 0 0.4rem 0;'>
        Factor Scores by Programme
    </div>
    """, unsafe_allow_html=True)
    st.caption("Adjust scores (1 = Low · 5 = High)")

    user_scores = {}
    for prog, defaults in DEFAULT_SCORES.items():
        with st.expander(prog):
            scores = []
            for factor, default in zip(FACTORS, defaults):
                val = st.slider(
                    factor,
                    min_value=1, max_value=5, value=default,
                    key=f"{prog}_{factor}",
                )
                scores.append(val)
            user_scores[prog] = scores

    st.divider()
    st.markdown("""
    <div style='font-size:0.68rem;color:#86868b;letter-spacing:0.07em;text-transform:uppercase;
                font-weight:600;margin-bottom:0.4rem;'>
        Model Weights
    </div>
    """, unsafe_allow_html=True)
    weights_df = pd.DataFrame(
        {"Factor": list(WEIGHTS.keys()), "Weight": list(WEIGHTS.values())}
    )
    st.dataframe(weights_df, hide_index=True, use_container_width=True)


# ─────────────────────────────────────────────
# COMPUTE MODEL OUTPUTS
# ─────────────────────────────────────────────
utilities     = compute_utility(user_scores, WEIGHTS)
probabilities = softmax(utilities)
best_choice   = predict_choice(probabilities)
best_prob     = probabilities[best_choice] * 100
best_util     = utilities[best_choice]


# ─────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────
st.markdown(f"""
<div style='text-align:center;padding:3rem 1rem 0.75rem 1rem;'>
    <div style='font-size:0.72rem;color:#86868b;letter-spacing:0.14em;text-transform:uppercase;
                font-weight:600;margin-bottom:0.6rem;'>
        Discrete Choice Model &nbsp;·&nbsp; Multinomial Logit
    </div>
    <div style='font-size:clamp(1.9rem,4.5vw,3.2rem);font-weight:700;
                color:#1d1d1f;letter-spacing:-0.04em;line-height:1.12;margin-bottom:0.5rem;'>
        {student_name}'s Programme<br>Decision Analysis
    </div>
    <div style='font-size:0.95rem;color:#86868b;font-weight:400;'>
        Real-time simulation based on weighted utility theory
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HERO PRODUCT CARD
# ─────────────────────────────────────────────

best_prob_val = probabilities[best_choice] * 100
best_util_val = utilities[best_choice]

hero_html = f"""
<div style="background:#ffffff; border-radius:28px; 
            box-shadow:0 8px 48px rgba(0,0,0,0.09), 0 2px 8px rgba(0,0,0,0.05); 
            border:1px solid #e8e8ed; padding:3rem 2.5rem; 
            margin:2rem 0 0.5rem 0; text-align:center;">

    <div style="font-size:0.68rem; color:#86868b; letter-spacing:0.14em; 
                text-transform:uppercase; font-weight:600; margin-bottom:1rem;">
        Predicted Programme Choice
    </div>

    <div style="font-size:clamp(2.4rem, 5.5vw, 4.2rem); font-weight:700; 
                color:#0071e3; letter-spacing:-0.035em; line-height:1.05; margin-bottom:0.6rem;">
        {best_choice}
    </div>

    <div style="width:48px; height:3px; background:linear-gradient(90deg, #0071e3, #34aadc); 
                border-radius:2px; margin:0 auto 1.8rem auto;"></div>

    <div style="display:flex; justify-content:center; align-items:flex-start; 
                gap:2.5rem; flex-wrap:wrap;">

        <div>
            <div style="font-size:2.1rem; font-weight:700; color:#1d1d1f; 
                        letter-spacing:-0.025em;">{best_prob_val:.1f}%</div>
            <div style="font-size:0.7rem; color:#86868b; margin-top:3px; 
                        letter-spacing:0.06em; text-transform:uppercase; font-weight:600;">
                Selection Probability
            </div>
        </div>

        <div style="width:1px; height:52px; background:#e8e8ed; align-self:center;"></div>

        <div>
            <div style="font-size:2.1rem; font-weight:700; color:#1d1d1f; 
                        letter-spacing:-0.025em;">{best_util_val:.4f}</div>
            <div style="font-size:0.7rem; color:#86868b; margin-top:3px; 
                        letter-spacing:0.06em; text-transform:uppercase; font-weight:600;">
                Utility Score
            </div>
        </div>

        <div style="width:1px; height:52px; background:#e8e8ed; align-self:center;"></div>

        <div>
            <div style="font-size:2.1rem; font-weight:700; color:#1d1d1f; 
                        letter-spacing:-0.025em;">#1</div>
            <div style="font-size:0.7rem; color:#86868b; margin-top:3px; 
                        letter-spacing:0.06em; text-transform:uppercase; font-weight:600;">
                Model Rank
            </div>
        </div>

    </div>

    <div style="margin-top:2rem; padding:0.9rem 1.5rem; background:#f5f5f7; 
                border-radius:12px; font-size:0.87rem; color:#86868b; line-height:1.6;">
        Based on the Multinomial Logit model, 
        <strong style='color:#1d1d1f;'>{best_choice}</strong> 
        maximises {student_name}'s weighted utility across all decision factors.
    </div>

</div>
"""

st.html(hero_html)

# ─────────────────────────────────────────────
# RESULTS TABLE 
# ─────────────────────────────────────────────
st.markdown("""
<div style='font-size:1.2rem;font-weight:700;color:#1d1d1f;
            letter-spacing:-0.025em;margin-bottom:0.75rem;'>
    Model Output &nbsp;·&nbsp;
    <span style='font-size:0.85rem;font-weight:500;color:#86868b;'>Utility &amp; Probability</span>
</div>
""", unsafe_allow_html=True)

results_df = pd.DataFrame({
    "Programme":       list(utilities.keys()),
    "Utility (U)":     list(utilities.values()),
    "Probability (P)": [f"{v*100:.2f}%" for v in probabilities.values()],
    "P (raw)":         list(probabilities.values()),
})
results_df = results_df.sort_values("Utility (U)", ascending=False).reset_index(drop=True)
results_df.index += 1

def highlight_best(row):
    return [
        "background-color:#e8f0fe;font-weight:600;color:#0071e3;" if row["Programme"] == best_choice
        else "color:#1d1d1f;"
        for _ in row
    ]

st.dataframe(
    results_df[["Programme", "Utility (U)", "Probability (P)"]].style.apply(highlight_best, axis=1),
    use_container_width=True,
    hide_index=False,
)

st.divider()

# ─────────────────────────────────────────────
# BAR CHART
# ─────────────────────────────────────────────
st.markdown("""
<div style='font-size:1.2rem;font-weight:700;color:#1d1d1f;
            letter-spacing:-0.025em;margin-bottom:0.75rem;'>
    Choice Probability &nbsp;·&nbsp;
    <span style='font-size:0.85rem;font-weight:500;color:#86868b;'>Comparative View</span>
</div>
""", unsafe_allow_html=True)

sorted_progs = results_df["Programme"].tolist()
sorted_probs = [probabilities[p] * 100 for p in sorted_progs]
bar_colours  = ["#0071e3" if p == best_choice else "#d2d2d7" for p in sorted_progs]

fig, ax = plt.subplots(figsize=(10, 4))
fig.patch.set_facecolor("#ffffff")
ax.set_facecolor("#ffffff")

bars = ax.barh(
    sorted_progs[::-1],
    sorted_probs[::-1],
    color=bar_colours[::-1],
    height=0.46,
)

for bar, val in zip(bars, sorted_probs[::-1]):
    ax.text(
        bar.get_width() + 0.4,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.1f}%",
        va="center", ha="left",
        fontsize=11, fontweight="600",
        color="#1d1d1f",
    )

# Remove ALL spines, ticks, axis lines
for spine in ax.spines.values():
    spine.set_visible(False)
ax.xaxis.set_visible(False)
ax.tick_params(left=False, bottom=False)
ax.tick_params(axis="y", labelsize=11, labelcolor="#1d1d1f", pad=10)
ax.set_xlim(0, max(sorted_probs) + 12)
ax.set_title(
    f"{student_name}'s Programme Choice Probabilities",
    fontsize=13, fontweight="700", color="#1d1d1f", pad=16, loc="left",
)

legend_patch = mpatches.Patch(color="#0071e3", label=f"Predicted: {best_choice}")
ax.legend(handles=[legend_patch], loc="lower right", fontsize=10,
          frameon=False, labelcolor="#0071e3")

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.divider()

# ─────────────────────────────────────────────
# INPUT SCORE MATRIX
# ─────────────────────────────────────────────
st.markdown("""
<div style='font-size:1.2rem;font-weight:700;color:#1d1d1f;
            letter-spacing:-0.025em;margin-bottom:0.75rem;'>
    Factor Score Matrix &nbsp;·&nbsp;
    <span style='font-size:0.85rem;font-weight:500;color:#86868b;'>Input Data</span>
</div>
""", unsafe_allow_html=True)

score_df = pd.DataFrame(user_scores, index=FACTORS).T
score_df.columns = FACTORS
score_df.index.name = "Programme"
st.dataframe(score_df.style.background_gradient(cmap="Blues", axis=None), use_container_width=True)

st.divider()

# ─────────────────────────────────────────────
# EXPANDERS DOCUMENTATION & THEORY
# ─────────────────────────────────────────────
with st.expander("📚  Model Documentation & Theory"):
    st.markdown("""
#### Utility Theory — Weighted Decision-Making

Each programme is assigned a **utility score** representing its overall attractiveness
to the decision maker, computed as a weighted sum of all factor scores:

> **U(i) = Σ w_j × x_ij**

where `w_j` is the weight of factor `j` and `x_ij` is the score of programme `i` on
factor `j`. Factors with higher weights contribute proportionally more to the final utility.

---

#### Why Multinomial Logit?

The **Multinomial Logit (MNL)** model converts utilities into choice probabilities
using the softmax function:

> **P(i) = exp(U_i) / Σ exp(U_j)**

MNL is appropriate here because it handles multiple mutually exclusive alternatives
naturally, produces valid probabilities summing to 1, and is grounded in random
utility theory — assuming each utility contains an unobservable stochastic component
following a Gumbel distribution.

---

#### Meaning of Probability Outputs

`P(i)` represents the **relative likelihood** of selection — not a deterministic
guarantee. A 45% probability for Engineering means that, across a population of
students with the same profile, Engineering would be chosen approximately 45% of the time.

---

#### Model Assumptions

| Assumption | Description |
|---|---|
| Rational decision maker | Aiman selects the alternative with maximum utility |
| Additive utility | Factor contributions are independent and combine linearly |
| Fixed weights | Weights reflect a pre-specified preference structure |
| IID errors | Stochastic components are Gumbel-distributed and independent (IIA property) |
    """)

with st.expander("🔬  Simulation & System Interpretation"):
    st.markdown("""
#### Input → Utility → Probability → Decision Pipeline

| Stage | Description |
|---|---|
| **Input** | Exogenous factor scores: Interest, Exam Results, Career, Location, Fees, Explore |
| **Utility** | Weighted sum → deterministic utility per programme |
| **Probability** | Softmax → introduces stochasticity, converts utilities to likelihoods |
| **Decision** | argmax P(i) → predicted programme choice |

---

#### Sensitivity Analysis via Sliders

Adjusting any factor score immediately propagates through the entire pipeline,
demonstrating real-time sensitivity analysis. Career Prospects (weight = 0.25)
produces a larger utility shift per unit than Location (weight = 0.10).

---

#### Link to Modeling & Simulation Concepts

- **System variables** — Factor scores are exogenous state variables; utilities and probabilities are system outputs.
- **Stochastic decision-making** — Softmax introduces probabilistic behaviour, simulating that real decisions are not perfectly deterministic.
- **Simulation of human behaviour** — The model formalises how a rational agent weighs trade-offs, enabling what-if experimentation without real-world trials.
    """)

with st.expander("Student Profile Comparison"):
    st.markdown("Comparing how three student archetypes decide under the same model framework:")

    profiles = {
        "Science-Focused Student": {
            "Pure Sciences":    [5, 5, 4, 3, 4, 2],
            "Applied Sciences": [4, 5, 4, 3, 3, 3],
            "Engineering":      [3, 5, 5, 2, 5, 2],
            "Accounting":       [2, 4, 3, 4, 4, 2],
            "Management":       [2, 3, 3, 5, 3, 3],
            "Arts":             [1, 2, 2, 4, 2, 4],
        },
        "Business-Oriented Student": {
            "Pure Sciences":    [2, 3, 3, 3, 4, 2],
            "Applied Sciences": [3, 3, 4, 3, 3, 3],
            "Engineering":      [2, 4, 4, 2, 5, 2],
            "Accounting":       [5, 5, 5, 4, 4, 2],
            "Management":       [4, 4, 4, 5, 3, 3],
            "Arts":             [2, 2, 2, 4, 2, 4],
        },
        "Creative Student": {
            "Pure Sciences":    [2, 3, 3, 3, 4, 3],
            "Applied Sciences": [3, 3, 3, 3, 3, 3],
            "Engineering":      [2, 3, 4, 2, 5, 2],
            "Accounting":       [2, 3, 3, 4, 4, 2],
            "Management":       [3, 3, 3, 5, 3, 4],
            "Arts":             [5, 4, 3, 4, 2, 5],
        },
    }

    comparison_rows = []
    for profile_name, scores in profiles.items():
        u = compute_utility(scores, WEIGHTS)
        p = softmax(u)
        best = predict_choice(p)
        comparison_rows.append({
            "Profile":          profile_name,
            "Predicted Choice": best,
            "Probability":      f"{p[best]*100:.1f}%",
            "Utility":          f"{u[best]:.4f}",
        })

    comp_df = pd.DataFrame(comparison_rows)
    st.dataframe(comp_df, hide_index=True, use_container_width=True)
    st.caption(
        "Different student profiles produce different predicted choices, "
        "demonstrating how the model simulates diverse decision behaviours "
        "within the same discrete choice framework."
    )


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div style='text-align:center;padding:2.5rem 1rem 0.5rem 1rem;'>
    <div style='width:32px;height:1px;background:#d2d2d7;margin:0 auto 1.25rem auto;'></div>
    <div style='font-size:0.75rem;color:#86868b;letter-spacing:0.02em;line-height:2;'>
        Programme Decision Analysis System
    </div>
</div>
""", unsafe_allow_html=True)