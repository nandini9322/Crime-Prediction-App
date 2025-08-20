import streamlit as st
import pandas as pd
import numpy as np
import re
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

st.set_page_config(page_title="Crime Type Prediction", layout="centered")

# ========= Helper: robust time-of-day =========
def hour_to_tod(h):
    if pd.isna(h): return "Unknown"
    h = int(h)
    if 5 <= h < 12:  return "Morning"
    if 12 <= h < 17: return "Afternoon"
    if 17 <= h < 21: return "Evening"
    return "Night"

# ========= Load & Train (cached) =========
@st.cache_resource(show_spinner=True)
def fit_models(csv_path: str):
    df = pd.read_csv("C:/Users/CHETANA BARAPATRE\OneDrive/Ringtones/OneDrive/Documents/crime_dataset_india.csv")

    # Build Time_of_Day from "Time of Occurrence"
    df["Hour"] = pd.to_datetime(df["Time of Occurrence"], errors="coerce").dt.hour
    df["Time_of_Day"] = df["Hour"].apply(hour_to_tod)

    # ---------- Structured model (no 'City' to avoid mismatch) ----------
    feat_cols = ["Victim Age", "Victim Gender", "Weapon Used", "Time_of_Day", "Crime Domain"]
    target_col = "Crime Description"

    # Clean types
    df["Victim Age"] = pd.to_numeric(df["Victim Age"], errors="coerce").fillna(df["Victim Age"].median()).astype(int)
    for c in ["Victim Gender", "Weapon Used", "Time_of_Day", "Crime Domain", target_col]:
        df[c] = df[c].astype(str)

    encoders = {}
    X_enc = pd.DataFrame()
    X_enc["Victim Age"] = df["Victim Age"]  # keep numeric

    for c in ["Victim Gender", "Weapon Used", "Time_of_Day", "Crime Domain"]:
        le = LabelEncoder()
        X_enc[c] = le.fit_transform(df[c])
        encoders[c] = le

    le_y = LabelEncoder()
    y = le_y.fit_transform(df[target_col])

    X_train, X_test, y_train, y_test = train_test_split(X_enc, y, test_size=0.2, random_state=42, stratify=y)

    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    # ---------- Text model (train on synthetic text made from columns) ----------
    # Compose a simple description per row to learn column-word → crime relations
    text_train = (
        df["Victim Gender"].str.lower() + " " +
        df["Weapon Used"].str.lower() + " " +
        df["Time_of_Day"].str.lower() + " " +
        df["Crime Domain"].str.lower()
    )

    tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=50000)
    X_text = tfidf.fit_transform(text_train)
    base_svc = LinearSVC()
    svc = CalibratedClassifierCV(base_svc, cv=3)  # adds predict_proba
    svc.fit(X_text, y)

    return rf, encoders, le_y, tfidf, svc

# ========= Knowledge base (IPC, punishments, domain) =========
KB = {
    "HOMICIDE": {
        "ipc": "Section 302 – Punishment for murder.",
        "punish": "Death penalty or life imprisonment and fine.",
        "action": "Rapid police response; secure the area; forensic team dispatch.",
        "risk": "High – Severe threat to life.",
        "domain": "Violent Crime"
    },
    "ATTEMPT TO MURDER": {
        "ipc": "Section 307 – Attempt to murder.",
        "punish": "Imprisonment up to 10 years (may extend to life) and fine.",
        "action": "Immediate medical help; 112 response; suspect containment.",
        "risk": "High",
        "domain": "Violent Crime"
    },
    "KIDNAPPING": {
        "ipc": "Section 365 – Kidnapping or abducting with intent to secretly and wrongfully confine a person.",
        "punish": "Imprisonment up to 7 years and fine.",
        "action": "Patrols in low-traffic zones; vehicle check-posts; CCTV coverage.",
        "risk": "Medium – Risk of harm or confinement.",
        "domain": "Other Crime"
    },
    "ROBBERY": {
        "ipc": "Section 392/394 – Robbery / Robbery causing hurt.",
        "punish": "Rigorous imprisonment up to 10 years (7 years minimum at highways) and fine.",
        "action": "Beat patrols; lighting; community watch; cash/valuables transport SOPs.",
        "risk": "Medium to High",
        "domain": "Violent Crime"
    },
    "BURGLARY": {
        "ipc": "Section 454 – Lurking house-trespass or house-breaking.",
        "punish": "Imprisonment up to 3 years and fine.",
        "action": "Night patrolling; alarms; reinforced locks; neighborhood watch.",
        "risk": "Medium",
        "domain": "Property Crime"
    },
    "THEFT": {
        "ipc": "Section 379 – Punishment for theft.",
        "punish": "Imprisonment up to 3 years, or fine, or both.",
        "action": "Asset marking; CCTV; lockers; anti-snatching drills.",
        "risk": "Low to Medium",
        "domain": "Property Crime"
    },
    "ASSAULT": {
        "ipc": "Sections 351/352/323 – Assault / use of criminal force / voluntarily causing hurt.",
        "punish": "Imprisonment up to 1 year or fine, or both (varies by section).",
        "action": "Crowd intervention training; quick response team; de-escalation.",
        "risk": "Medium",
        "domain": "Violent Crime"
    },
    "SEXUAL ASSAULT": {
        "ipc": "Section 354 – Assault or criminal force to woman with intent to outrage modesty.",
        "punish": "Imprisonment 1–5 years and fine.",
        "action": "Safe corridors; helplines; patrolling near schools/colleges.",
        "risk": "High",
        "domain": "Violent Crime"
    },
    "RAPE": {
        "ipc": "Section 376 – Punishment for rape.",
        "punish": "Rigorous imprisonment (min 10 years) up to life and fine.",
        "action": "Immediate medico-legal protocol; survivor support cell; fast-track FIR.",
        "risk": "High",
        "domain": "Violent Crime"
    },
    "VANDALISM": {
        "ipc": "Section 427 – Mischief causing damage.",
        "punish": "Imprisonment up to 2 years, or fine, or both.",
        "action": "Surveillance at hotspots; quick restoration; community reporting.",
        "risk": "Low to Medium",
        "domain": "Property Crime"
    },
    "FRAUD": {
        "ipc": "Section 420 – Cheating and dishonestly inducing delivery of property.",
        "punish": "Imprisonment up to 7 years and fine.",
        "action": "Bank/OTP awareness; cyber cells; transaction monitoring.",
        "risk": "Low to Medium",
        "domain": "Other Crime"
    },
    "IDENTITY THEFT": {
        "ipc": "IT Act + Section 419/420 IPC – Cheating/impersonation (as applicable).",
        "punish": "Varies by sections; up to 3–7 years and fine.",
        "action": "2FA; SIM-swap protection; report to cyber cell.",
        "risk": "Low to Medium",
        "domain": "Other Crime"
    }, 
    "DRUG TRAFFICKING": {
        "ipc": "Section 21 & 22 – Narcotic Drugs and Psychotropic Substances Act, 1985.",
        "punish": "Rigorous imprisonment up to 10 years and fine up to ₹1 lakh. In severe cases, imprisonment up to 20 years and fine up to ₹2 lakh.",
        "action": "Strict border control, random vehicle checks, undercover operations, and public awareness campaigns.",
        "risk": "High – Major threat to public health and law & order.",
        "domain": "Narcotics Crime"
    },    
}
DEFAULT_ENTRY = {
    "ipc": "Section N/A – Not available.",
    "punish": "Not available.",
    "action": "General safety measures: patrolling, CCTV, community alerts.",
    "risk": "Unknown",
    "domain": "Other Crime"
}

# ========= Strong keyword rules (override if matched) =========
RULES = [
    (r"\b(kill|killed|murder|murdered|stabbed|shot|strangl|gunshot|beaten to death|poisoned)\b", "HOMICIDE", 0.95),
    (r"\b(attempt(ed)? to murder|tried to kill)\b", "ATTEMPT TO MURDER", 0.9),
    (r"\b(kidnap|kidnapp|abduct|abduction|forced into|dragged into (car|van)|hostage)\b", "KIDNAPPING", 0.9),
    (r"\b(rob|robbed|robbery|snatch|snatched|chain snatch|loot|looted|carjack)\b", "ROBBERY", 0.85),
    (r"\b(burglary|break[- ]?in|house[- ]?breaking|trespass)\b", "BURGLARY", 0.8),
    (r"\b(theft|stole|stolen|pickpocket)\b", "THEFT", 0.75),
    (r"\b(assault|attacked|beaten|beat up|hit|punched|slapped)\b", "ASSAULT", 0.75),
    (r"\b(rape|raped|sexual assault|molest|molestation)\b", "RAPE", 0.95),
    (r"\b(vandalism|damaged property|smashed|graffiti)\b", "VANDALISM", 0.75),
    (r"\b(fraud|scam|cheat|cheated|phishing|otp|identity theft)\b", "FRAUD", 0.75),
]

# ========= NLP: extract context from user text =========
def normalize_text(s: str) -> str:
    s = s.lower()
    # Map synonyms to canonical tokens to help the text model
    synonym_map = {
        r"\bkilled\b": " homicide ",
        r"\bmurder(ed)?\b": " homicide ",
        r"\bshot\b": " firearm homicide ",
        r"\bstab(bed)?\b": " knife homicide ",
        r"\bstrangl\w*\b": " homicide ",
        r"\bpoison(ed)?\b": " poison homicide ",
        r"\bkidnap(ped|ping)?\b": " kidnapping ",
        r"\babduct(ed|ion)?\b": " kidnapping ",
        r"\brob(bery|bed)?\b": " robbery ",
        r"\bsnatch(ed|ing)?\b": " robbery ",
        r"\bbreak[- ]?in\b": " burglary ",
        r"\btheft\b": " theft ",
        r"\bmolest(ation)?\b": " sexual assault ",
    }
    for pat, rep in synonym_map.items():
        s = re.sub(pat, rep, s)
    return s

def parse_context(user_input: str):
    text = user_input.lower()

    # Age
    age_match = re.findall(r"\b(\d{1,2})\b", text)
    age = int(age_match[0]) if age_match else 25
    if re.search(r"\b(child|kid|boy|girl|minor|underage)\b", text):  # bias <18 if minor words
        age = min(age, 17) if age_match else 16

    # Gender (victim focus)
    if re.search(r"\b(woman|female|girl|she|her)\b", text):
        gender = "F"
    elif re.search(r"\b(man|male|boy|he|him)\b", text):
        gender = "M"
    else:
        gender = "Other"

    # Weapon
    if re.search(r"\b(knife|blade|machete)\b", text): weapon = "Knife"
    elif re.search(r"\b(gun|pistol|revolver|rifle|shot)\b", text): weapon = "Firearm"
    elif re.search(r"\b(stick|bat|rod|stone|blunt)\b", text): weapon = "Blunt Object"
    elif re.search(r"\b(acid)\b", text): weapon = "Acid"
    elif re.search(r"\b(poison)\b", text): weapon = "Poison"
    else: weapon = "Other"

    # Time of day
    if re.search(r"\bmorning|dawn\b", text): tod = "Morning"
    elif re.search(r"\bafternoon|noon\b", text): tod = "Afternoon"
    elif re.search(r"\bevening|dusk\b", text): tod = "Evening"
    elif re.search(r"\bnight|midnight|late night\b", text): tod = "Night"
    else: tod = "Night"  # conservative default

    # Location (for display only)
    if re.search(r"\b(street|road|lane|highway|bypass)\b", text):
        location = "Street (Low Traffic)" if re.search(r"less[- ]?crowd|low[- ]?traffic", text) else "Street"
    elif re.search(r"\b(home|house|apartment|residence)\b", text):
        location = "Home"
    elif re.search(r"\b(school|college|campus|hostel)\b", text):
        location = "Educational Premises"
    elif re.search(r"\b(office|factory|workplace)\b", text):
        location = "Workplace"
    elif re.search(r"\b(bus|train|metro|cab|taxi|auto|van|car)\b", text):
        location = "Vehicle/Transit"
    else:
        location = "Other"

    return age, gender, weapon, tod, location

def rule_hit(user_input: str):
    text = user_input.lower()
    for pat, label, conf in RULES:
        if re.search(pat, text):
            return label, conf, pat
    return None, 0.0, None

# ========= Predict (hybrid fusion) =========
def hybrid_predict(user_input, rf, encoders, le_y, tfidf, svc):
    age, gender, weapon, tod, location = parse_context(user_input)

    # 1) Strong rule check
    rule_label, rule_conf, matched_pat = rule_hit(user_input)
    rule_entry = KB.get(rule_label, DEFAULT_ENTRY) if rule_label else None

    # 2) Text model (TF-IDF)
    norm_text = normalize_text(user_input)
    text_vec = tfidf.transform([norm_text])
    text_proba = svc.predict_proba(text_vec)[0]
    text_idx = int(np.argmax(text_proba))
    text_conf = float(np.max(text_proba))
    text_label = le_y.inverse_transform([text_idx])[0].upper()

    # 3) Structured model
    # Choose domain hint from rule/text
    domain_hint = (KB.get(rule_label, DEFAULT_ENTRY)["domain"] if rule_label
                   else KB.get(text_label, DEFAULT_ENTRY)["domain"])
    domain_value = domain_hint if domain_hint in encoders["Crime Domain"].classes_ else encoders["Crime Domain"].classes_[0]

    def safe_enc(col, val):
        le = encoders[col]
        if val in le.classes_:
            return int(le.transform([val])[0])
        # unseen -> map to first class
        return int(le.transform([le.classes_[0]])[0])

    X_struct = [
        age,
        safe_enc("Victim Gender", {"M": "M", "F": "F"}.get(gender, "Other")),
        safe_enc("Weapon Used", weapon if weapon in encoders["Weapon Used"].classes_ else "Other"),
        safe_enc("Time_of_Day", tod),
        safe_enc("Crime Domain", domain_value),
    ]
    proba_struct = rf.predict_proba([X_struct])[0]
    struct_idx = int(np.argmax(proba_struct))
    struct_conf = float(np.max(proba_struct))
    struct_label = le_y.inverse_transform([struct_idx])[0].upper()

    # 4) Fusion logic
    candidates = []
    if rule_label:
        candidates.append((rule_label, rule_conf, "rule", matched_pat))
    candidates.append((text_label, text_conf, "text", None))
    candidates.append((struct_label, struct_conf, "structured", None))

    # weight rule > text > structured
    weights = {"rule": 0.6, "text": 0.3, "structured": 0.1}
    scores = {}
    for lbl, conf, src, _ in candidates:
        scores[lbl] = scores.get(lbl, 0.0) + weights[src]*conf

    final_label = max(scores.items(), key=lambda x: x[1])[0]
    final_conf = min(0.99, scores[final_label])  # clip

    # Attach IPC info
    kb_entry = KB.get(final_label, DEFAULT_ENTRY)

    # Risk heuristic
    hotspot = "Moderate to High" if final_label in ["HOMICIDE","RAPE","ROBBERY","KIDNAPPING","ATTEMPT TO MURDER"] else "Low to Medium"
    esc_risk = kb_entry["risk"]

    # Build explanation
    why = []
    if rule_label:
        why.append(f"Rule matched: {rule_label} via {matched_pat} (conf {rule_conf:.2f})")
    why.append(f"Text model: {text_label} ({text_conf:.2f})")
    why.append(f"Structured model: {struct_label} ({struct_conf:.2f})")
    why.append(f"Features → Age:{age}, Gender:{gender}, Weapon:{weapon}, Time:{tod}, Domain hint:{domain_hint}")
    return {
        "label": final_label,
        "confidence": final_conf,
        "tod": tod,
        "location": location,
        "ipc": kb_entry["ipc"],
        "punish": kb_entry["punish"],
        "hotspot": hotspot,
        "action": kb_entry["action"],
        "risk": esc_risk,
        "why": why
    }

# ========= UI =========
st.markdown("""
    <style>
    div.stButton > button:first-child {
        background-color: #ff4b4b;
        color: white;
        padding: 12px 25px;
        font-size: 18px;
        border-radius: 8px;
        border: none;
        box-shadow: 0 0 20px #ff4b4b;
        transition: all 0.3s ease-in-out;
        font-weight: bold;
    }
    div.stButton > button:first-child:hover {
        box-shadow: 0 0 40px #ff1c1c;
        transform: scale(1.05);
        background-color: #ff1c1c;
    }
    </style>
""", unsafe_allow_html=True)
st.title("🚔 Crime Type Prediction (Hybrid ML + Rules)")
st.caption("Enter a natural-language incident description. The system fuses strong keyword rules, a text classifier, and a structured model.")

# Train/load models
rf, encoders, le_y, tfidf, svc = fit_models("crime_dataset_india.csv")

user_text = st.text_area("Incident Description", height=120, placeholder="e.g., a boy is killed by a man who is drunk on a less crowded street at night")

if st.button("Predict Crime"):
    if not user_text.strip():
        st.warning("Please enter a description.")
    else:
        out = hybrid_predict(user_text, rf, encoders, le_y, tfidf, svc)

        st.markdown(f"""
Crime Type: {out['label']}
  
Confidence Score: {out['confidence']*100:.2f}%  

Time of Day: {out['tod']}  

Location: {out['location']}  

IPC: {out['ipc']}  

Punishment: {out['punish']}  

Crime Hotspot Level: {out['hotspot']}  

Recommended Action Before Crime: {out['action']}  

Escalation Risk: {out['risk']}
""")

        with st.expander("Why this prediction?"):
            for line in out["why"]:
                st.markdown(f"- {line}")

# Optional: quick stats tab
with st.expander("Dataset quick statistics"):
    df = pd.read_csv("C:/Users/ASUS/Downloads/crime_mobile_api\crime_dataset_india.csv")
    st.write("Rows:", len(df))
    st.bar_chart(df["Crime Description"].value_counts().head(10))