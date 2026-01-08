# ==========================================================
# Milestone 4: Skill Gap Analysis Dashboard (FINAL VERSION)
# ==========================================================

import streamlit as st
import pandas as pd
import re
import PyPDF2
import docx
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------
# Page Config
# ----------------------------------------------------------
st.set_page_config(
    page_title="Skill Gap Analysis Dashboard",
    layout="wide"
)

# ----------------------------------------------------------
# Custom Styling
# ----------------------------------------------------------
st.markdown("""
<style>
.card {
    padding: 30px;
    border-radius: 18px;
    color: white;
    text-align: center;
    font-weight: bold;
}
.blue {background: linear-gradient(135deg,#667eea,#764ba2);}
.green {background: linear-gradient(135deg,#43cea2,#185a9d);}
.red {background: linear-gradient(135deg,#ff416c,#ff4b2b);}
.orange {background: linear-gradient(135deg,#f7971e,#ffd200);}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------
# Title
# ----------------------------------------------------------
st.markdown("## 🌟 Skill Gap Analysis Dashboard")
st.caption("End-to-End Resume vs Job Description Analysis (Milestone 1–4)")

# ----------------------------------------------------------
# Sidebar Upload
# ----------------------------------------------------------
st.sidebar.header("📂 Upload Files")

resume_file = st.sidebar.file_uploader(
    "Upload Resume (TXT / PDF / DOCX)",
    type=["txt","pdf","docx"]
)

jd_file = st.sidebar.file_uploader(
    "Upload Job Description (TXT / PDF / DOCX)",
    type=["txt","pdf","docx"]
)

# ----------------------------------------------------------
# File Reading Function
# ----------------------------------------------------------
def read_file(file):
    if file is None:
        return ""
    if file.name.endswith(".txt"):
        return file.read().decode("utf-8", errors="ignore").lower()
    elif file.name.endswith(".pdf"):
        reader = PyPDF2.PdfReader(file)
        return " ".join(page.extract_text() or "" for page in reader.pages).lower()
    elif file.name.endswith(".docx"):
        doc = docx.Document(file)
        return " ".join(p.text for p in doc.paragraphs).lower()
    return ""

resume_text = read_file(resume_file)
jd_text = read_file(jd_file)

# ----------------------------------------------------------
# MASTER SKILL CATALOG (IMPORTANT)
# ----------------------------------------------------------
MASTER_SKILLS = [
    "python","java","sql","machine learning","deep learning",
    "aws","cloud","statistics","communication",
    "data analysis","project management","excel",
    "power bi","tableau","html","css","javascript",
    "data structures","algorithms","nosql",
    "leadership","problem solving"
]

# ----------------------------------------------------------
# Skill Extraction (Milestone 1 & 2)
# ----------------------------------------------------------
def extract_skills(text):
    found = set()
    for skill in MASTER_SKILLS:
        if skill in text:
            found.add(skill)
    return found

resume_skills = extract_skills(resume_text)
jd_skills = extract_skills(jd_text)

# ----------------------------------------------------------
# Expected JD Skill Set (Role-Based)
# ----------------------------------------------------------
EXPECTED_JD_SKILLS = set([
    "python","sql","machine learning",
    "aws","communication","data analysis",
    "statistics","project management"
])

# ----------------------------------------------------------
# Skill Gap Analysis (Milestone 3)
# ----------------------------------------------------------
matched_skills = resume_skills & EXPECTED_JD_SKILLS
missing_skills = EXPECTED_JD_SKILLS - resume_skills
partial_skills = resume_skills - matched_skills

overall_match = round(
    ((len(matched_skills) + 0.5 * len(partial_skills)) / len(EXPECTED_JD_SKILLS)) * 100,
    2
)

# ----------------------------------------------------------
# Skill Similarity using TF-IDF
# ----------------------------------------------------------
rows = []
if resume_skills and EXPECTED_JD_SKILLS:
    combined = list(resume_skills | EXPECTED_JD_SKILLS)
    tfidf = TfidfVectorizer().fit_transform(combined)
    sim = cosine_similarity(tfidf)

    for skill in EXPECTED_JD_SKILLS:
        idx = combined.index(skill)
        rows.append([skill.title(), round(sim[idx].max() * 100, 2)])
else:
    for skill in EXPECTED_JD_SKILLS:
        rows.append([skill.title(), 0])

df_similarity = pd.DataFrame(rows, columns=["Skill", "Match %"])

# ----------------------------------------------------------
# Dashboard Output (Milestone 4)
# ----------------------------------------------------------
if resume_file and jd_file:

    c1, c2, c3, c4 = st.columns(4)

    c1.markdown(
        f"<div class='card blue'>🎯 Overall Match<br><h1>{overall_match}%</h1></div>",
        unsafe_allow_html=True
    )
    c2.markdown(
        f"<div class='card green'>✅ Matched Skills<br><h1>{len(matched_skills)}</h1></div>",
        unsafe_allow_html=True
    )
    c3.markdown(
        f"<div class='card orange'>⚠️ Partial Skills<br><h1>{len(partial_skills)}</h1></div>",
        unsafe_allow_html=True
    )
    c4.markdown(
        f"<div class='card red'>❌ Missing Skills<br><h1>{len(missing_skills)}</h1></div>",
        unsafe_allow_html=True
    )

    st.divider()

    # ------------------------------------------------------
    # Skill Comparison Bar Chart
    # ------------------------------------------------------
    st.subheader("📊 Skill Comparison Chart")
    df_plot = df_similarity.set_index("Skill")
    st.bar_chart(df_plot)

    # ------------------------------------------------------
    # Radar Chart
    # ------------------------------------------------------
    st.subheader("📈 Skill Profile Radar")
    labels = df_similarity["Skill"]
    values = df_similarity["Match %"]
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False)

    values = np.append(values, values.iloc[0])
    angles = np.append(angles, angles[0])

    fig, ax = plt.subplots(subplot_kw=dict(polar=True))
    ax.plot(angles, values, linewidth=2)
    ax.fill(angles, values, alpha=0.3)
    ax.set_thetagrids(angles[:-1] * 180 / np.pi, labels)
    st.pyplot(fig)

    # ------------------------------------------------------
    # Skill Lists
    # ------------------------------------------------------
    colA, colB = st.columns(2)
    colA.success("✅ **Matched Skills**\n\n" + ", ".join(matched_skills) if matched_skills else "No matched skills")
    colB.error("❌ **Missing Skills**\n\n" + ", ".join(missing_skills) if missing_skills else "No missing skills")

    # ------------------------------------------------------
    # Recommendations
    # ------------------------------------------------------
    st.subheader("📚 Upskilling Recommendations")
    for skill in missing_skills:
        st.info(f"🔹 Learn **{skill.title()}** to improve your job readiness")

    # ------------------------------------------------------
    # Table + Download
    # ------------------------------------------------------
    st.subheader("📋 Skill Similarity Table")
    st.dataframe(df_similarity)

    st.download_button(
        "⬇️ Download Skill Gap Report (CSV)",
        df_similarity.to_csv(index=False),
        "skill_gap_report.csv",
        "text/csv"
    )

else:
    st.warning("⬅️ Please upload both Resume and Job Description files.")
