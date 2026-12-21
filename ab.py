# ==============================================================================
# Project: Hybrid Medical Symptom Checker & Diagnostic Test Chatbot
# Architecture: Gemini API (NLU Entity Extraction) + Deterministic Rule-Based KB
# Environment: Google Colab (Clean Messenger UI via Gradio)
# ==============================================================================

import subprocess
import sys

def ensure_package(pkg_name, import_name=None):
    try:
        __import__(import_name or pkg_name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg_name])

ensure_package("gradio")
ensure_package("google-genai", "google.genai")
ensure_package("pydantic")
ensure_package("nltk")

import os
import re
import json
import inspect
from typing import List, Literal
import gradio as gr
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

# Try loading GEMINI_API_KEY from Colab Secrets or Environment automatically
DEFAULT_API_KEY = os.environ.get("GEMINI_API_KEY", "")
if not DEFAULT_API_KEY:
    try:
        from google.colab import userdata
        DEFAULT_API_KEY = userdata.get("GEMINI_API_KEY") or ""
    except Exception:
        DEFAULT_API_KEY = ""

# ------------------------------------------------------------------------------
# 1. PREDEFINED IN-MEMORY MEDICAL KNOWLEDGE BASE (18 Diseases - Deterministic)
# ------------------------------------------------------------------------------
MEDICAL_KB = {
    "Dengue Fever": {
        "primary_symptoms": ["fever", "headache", "eye_pain", "joint_pain", "muscle_pain"],
        "secondary_symptoms": ["rash", "nausea", "vomiting", "fatigue", "bleeding_gums"],
        "followup_questions": {
            "eye_pain": "Are you experiencing pain behind your eyes?",
            "joint_pain": "Do you have severe joint or bone pain?",
            "rash": "Have you noticed any red skin rashes or spots?"
        },
        "diagnostic_tests": [
            "Dengue NS1 Antigen Test (within first 5 days of fever)",
            "Complete Blood Count (CBC - to monitor Platelets & WBC)",
            "Dengue IgM / IgG Antibody Test"
        ]
    },
    "Malaria": {
        "primary_symptoms": ["fever", "chills", "sweating", "headache"],
        "secondary_symptoms": ["nausea", "vomiting", "muscle_pain", "fatigue"],
        "followup_questions": {
            "chills": "Are you having intense shivering or chills?",
            "sweating": "Does your fever subside with heavy sweating?"
        },
        "diagnostic_tests": [
            "Malaria Parasite (MP) Blood Smear Test",
            "Rapid Diagnostic Test (RDT) for Malaria Antigen",
            "Complete Blood Count (CBC)"
        ]
    },
    "Typhoid Fever": {
        "primary_symptoms": ["fever", "abdominal_pain", "weakness", "headache"],
        "secondary_symptoms": ["loss_of_appetite", "constipation", "diarrhea"],
        "followup_questions": {
            "abdominal_pain": "Do you have persistent stomach or abdominal pain?",
            "loss_of_appetite": "Have you experienced a noticeable loss of appetite?"
        },
        "diagnostic_tests": [
            "Typhidot (IgM/IgG) Test",
            "Blood Culture Test (Gold Standard)",
            "Widal Test & Complete Blood Count (CBC)"
        ]
    },
    "Common Cold (Viral URI)": {
        "primary_symptoms": ["runny_nose", "sneezing", "sore_throat", "nasal_congestion"],
        "secondary_symptoms": ["cough", "headache", "fatigue", "mild_fever"],
        "followup_questions": {
            "runny_nose": "Do you have a runny or stuffy nose?",
            "sneezing": "Are you sneezing frequently along with a scratchy throat?"
        },
        "diagnostic_tests": [
            "Clinical Physical Examination (Usually no lab test needed)",
            "Complete Blood Count (CBC) if symptoms last over 10 days"
        ]
    },
    "Influenza (Seasonal Flu)": {
        "primary_symptoms": ["fever", "cough", "sore_throat", "muscle_pain", "fatigue"],
        "secondary_symptoms": ["chills", "headache", "runny_nose", "nasal_congestion"],
        "followup_questions": {
            "sore_throat": "Do you have a sore throat along with your fever?",
            "muscle_pain": "Did body aches and fatigue start suddenly?"
        },
        "diagnostic_tests": [
            "Rapid Influenza Diagnostic Test (RIDT)",
            "Nasal / Throat Swab RT-PCR",
            "Complete Blood Count (CBC)"
        ]
    },
    "COVID-19": {
        "primary_symptoms": ["fever", "cough", "loss_of_taste_smell", "fatigue"],
        "secondary_symptoms": ["sore_throat", "shortness_of_breath", "muscle_pain", "headache"],
        "followup_questions": {
            "loss_of_taste_smell": "Have you noticed a loss of taste or smell?",
            "shortness_of_breath": "Are you experiencing any shortness of breath?"
        },
        "diagnostic_tests": [
            "COVID-19 RT-PCR Swab Test",
            "Rapid Antigen Test (RAT)",
            "CBC & C-Reactive Protein (CRP)"
        ]
    },
    "Pneumonia": {
        "primary_symptoms": ["cough", "fever", "shortness_of_breath", "chest_pain"],
        "secondary_symptoms": ["chills", "fatigue", "sweating"],
        "followup_questions": {
            "chest_pain": "Do you feel sharp chest pain when breathing or coughing?",
            "shortness_of_breath": "Are you feeling short of breath even while resting?"
        },
        "diagnostic_tests": [
            "Chest X-Ray (PA View)",
            "Sputum Culture & Gram Stain",
            "Complete Blood Count (CBC) & Pulse Oximetry"
        ]
    },
    "Bronchial Asthma": {
        "primary_symptoms": ["wheezing", "shortness_of_breath", "chest_tightness", "cough"],
        "secondary_symptoms": ["fatigue", "nasal_congestion"],
        "followup_questions": {
            "wheezing": "Do you hear a whistling or wheezing sound when exhaling?",
            "chest_tightness": "Does your chest feel tight, especially at night or in dusty air?"
        },
        "diagnostic_tests": [
            "Spirometry (Pulmonary Function Test)",
            "Peak Expiratory Flow Rate (PEFR)",
            "Chest X-Ray & Serum IgE Levels"
        ]
    },
    "Gastroenteritis (Food Poisoning)": {
        "primary_symptoms": ["diarrhea", "vomiting", "abdominal_pain", "nausea"],
        "secondary_symptoms": ["fever", "weakness", "loss_of_appetite"],
        "followup_questions": {
            "diarrhea": "Are you having watery stools or loose motions?",
            "vomiting": "Did these symptoms start shortly after eating outside food?"
        },
        "diagnostic_tests": [
            "Stool Routine Examination (Stool R/E) & Culture",
            "Serum Electrolytes (Sodium, Potassium)",
            "Complete Blood Count (CBC)"
        ]
    },
    "Gastritis / Acid Reflux (GERD)": {
        "primary_symptoms": ["heartburn", "acidity", "abdominal_pain", "bloating"],
        "secondary_symptoms": ["nausea", "loss_of_appetite", "chest_pain"],
        "followup_questions": {
            "heartburn": "Do you feel a burning sensation in your chest or upper stomach after meals?",
            "bloating": "Do you experience frequent bloating, gas, or sour burps?"
        },
        "diagnostic_tests": [
            "H. Pylori Stool Antigen or Urea Breath Test",
            "Upper GI Endoscopy (if chronic)",
            "Abdominal Ultrasound"
        ]
    },
    "Urinary Tract Infection (UTI)": {
        "primary_symptoms": ["burning_urination", "frequent_urination", "lower_abdominal_pain", "cloudy_urine"],
        "secondary_symptoms": ["fever", "back_pain", "nausea"],
        "followup_questions": {
            "burning_urination": "Do you feel pain or a burning sensation while passing urine?",
            "frequent_urination": "Do you feel a frequent urge to urinate with small amounts?"
        },
        "diagnostic_tests": [
            "Urine Routine Examination (Urine R/E)",
            "Urine Culture & Sensitivity (C/S)",
            "Complete Blood Count (CBC)"
        ]
    },
    "Kidney Stones (Renal Calculi)": {
        "primary_symptoms": ["flank_pain", "painful_urination", "blood_in_urine", "lower_abdominal_pain"],
        "secondary_symptoms": ["nausea", "vomiting", "frequent_urination"],
        "followup_questions": {
            "flank_pain": "Do you have sharp pain in your lower back or side radiating to the groin?",
            "blood_in_urine": "Have you noticed pink, red, or brownish urine?"
        },
        "diagnostic_tests": [
            "Ultrasound KUB (Kidney, Ureter, Bladder)",
            "Non-Contrast CT KUB Scan",
            "Urine Routine Examination & Serum Creatinine"
        ]
    },
    "Diabetes Mellitus": {
        "primary_symptoms": ["frequent_urination", "excessive_thirst", "increased_hunger", "unexplained_weight_loss"],
        "secondary_symptoms": ["fatigue", "blurred_vision", "slow_healing_wounds"],
        "followup_questions": {
            "excessive_thirst": "Do you feel unusually thirsty throughout the day?",
            "unexplained_weight_loss": "Have you lost weight recently without trying?"
        },
        "diagnostic_tests": [
            "HbA1c (Glycated Hemoglobin) Test",
            "Fasting Blood Sugar (FBS)",
            "Random Blood Sugar (RBS)"
        ]
    },
    "Hypertension (High Blood Pressure)": {
        "primary_symptoms": ["headache", "dizziness", "blurred_vision", "chest_tightness"],
        "secondary_symptoms": ["shortness_of_breath", "nosebleed", "fatigue"],
        "followup_questions": {
            "dizziness": "Do you experience frequent dizziness or headaches at the back of your head?",
            "blurred_vision": "Have you noticed sudden episodes of blurred vision?"
        },
        "diagnostic_tests": [
            "Digital Blood Pressure Monitoring (Multiple Readings)",
            "Electrocardiogram (ECG)",
            "Lipid Profile & Renal Function Tests (RFTs)"
        ]
    },
    "Migraine": {
        "primary_symptoms": ["throbbing_headache", "light_sensitivity", "sound_sensitivity", "nausea"],
        "secondary_symptoms": ["vomiting", "blurred_vision", "headache"],
        "followup_questions": {
            "light_sensitivity": "Does bright light or loud noise make your headache worse?",
            "throbbing_headache": "Is the pain pulsing or throbbing on one side of your head?"
        },
        "diagnostic_tests": [
            "Clinical Neurological Examination",
            "MRI or CT Scan of Brain (to rule out secondary causes)"
        ]
    },
    "Iron Deficiency Anemia": {
        "primary_symptoms": ["fatigue", "weakness", "pale_skin", "shortness_of_breath"],
        "secondary_symptoms": ["dizziness", "cold_hands_feet", "headache"],
        "followup_questions": {
            "pale_skin": "Have you noticed unusually pale skin, nails, or inner lower eyelids?",
            "dizziness": "Do you feel lightheaded or dizzy when standing up quickly?"
        },
        "diagnostic_tests": [
            "Complete Blood Count (CBC - Hemoglobin & MCV)",
            "Serum Ferritin & Iron Profile",
            "Vitamin B12 & Folate Levels"
        ]
    },
    "Jaundice / Viral Hepatitis": {
        "primary_symptoms": ["yellow_eyes_skin", "dark_urine", "abdominal_pain", "nausea"],
        "secondary_symptoms": ["fatigue", "loss_of_appetite", "vomiting", "fever"],
        "followup_questions": {
            "yellow_eyes_skin": "Have the whites of your eyes or skin turned yellowish?",
            "dark_urine": "Is your urine noticeably dark yellow or tea-colored?"
        },
        "diagnostic_tests": [
            "Liver Function Tests (LFTs - Serum Bilirubin, ALT, AST)",
            "Hepatitis A, B, C & E Viral Screening",
            "Abdominal Ultrasound"
        ]
    },
    "Hypothyroidism": {
        "primary_symptoms": ["unexplained_weight_gain", "fatigue", "cold_intolerance", "dry_skin"],
        "secondary_symptoms": ["hair_loss", "constipation", "muscle_pain", "weakness"],
        "followup_questions": {
            "cold_intolerance": "Do you feel unusually sensitive to cold temperatures?",
            "unexplained_weight_gain": "Have you experienced unexplained weight gain or sluggishness?"
        },
        "diagnostic_tests": [
            "Thyroid Function Profile (TSH, Free T3, Free T4)",
            "Anti-TPO Antibodies Test",
            "Lipid Profile"
        ]
    }
}

# Collect every canonical symptom key from MEDICAL_KB
ALL_VALID_SYMPTOMS = sorted({
    sym
    for info in MEDICAL_KB.values()
    for sym in (
        info["primary_symptoms"]
        + info["secondary_symptoms"]
        + list(info["followup_questions"].keys())
    )
})

# ------------------------------------------------------------------------------
# 2. LOCAL FALLBACK LEXICON (Used if API Key is empty or offline)
# ------------------------------------------------------------------------------
SYNONYM_MAP = {
    "high temperature": "fever", "temperature": "fever", "fever": "fever", "bukhar": "fever",
    "mild fever": "mild_fever", "throbbing headache": "throbbing_headache",
    "migraine": "throbbing_headache", "headache": "headache", "sar dard": "headache",
    "eye pain": "eye_pain", "pain behind eyes": "eye_pain",
    "yellow eyes": "yellow_eyes_skin", "yellow skin": "yellow_eyes_skin", "jaundice": "yellow_eyes_skin",
    "sore throat": "sore_throat", "throat pain": "sore_throat", "gala kharab": "sore_throat",
    "runny nose": "runny_nose", "nazla": "runny_nose", "stuffy nose": "nasal_congestion",
    "sneezing": "sneezing", "nosebleed": "nosebleed",
    "loss of taste": "loss_of_taste_smell", "loss of smell": "loss_of_taste_smell",
    "cough": "cough", "coughing": "cough", "khansi": "cough",
    "shortness of breath": "shortness_of_breath", "breathless": "shortness_of_breath",
    "wheezing": "wheezing", "chest pain": "chest_pain", "chest tightness": "chest_tightness",
    "joint pain": "joint_pain", "muscle pain": "muscle_pain", "body pain": "muscle_pain",
    "body ache": "muscle_pain", "back pain": "back_pain", "flank pain": "flank_pain",
    "fatigue": "fatigue", "tired": "fatigue", "thakan": "fatigue",
    "weakness": "weakness", "weak": "weakness", "kamzori": "weakness",
    "chills": "chills", "shivering": "chills", "sweating": "sweating",
    "skin rash": "rash", "rash": "rash", "bleeding gums": "bleeding_gums",
    "pale skin": "pale_skin", "pale": "pale_skin", "dry skin": "dry_skin",
    "hair loss": "hair_loss", "slow healing": "slow_healing_wounds",
    "nausea": "nausea", "vomiting": "vomiting", "ulti": "vomiting",
    "abdominal pain": "abdominal_pain", "stomach pain": "abdominal_pain", "pait dard": "abdominal_pain",
    "lower abdominal pain": "lower_abdominal_pain", "loss of appetite": "loss_of_appetite",
    "constipation": "constipation", "diarrhea": "diarrhea", "loose motion": "diarrhea",
    "heartburn": "heartburn", "acidity": "acidity", "bloating": "bloating",
    "frequent urination": "frequent_urination", "burning urination": "burning_urination",
    "painful urination": "painful_urination", "cloudy urine": "cloudy_urine",
    "dark urine": "dark_urine", "blood in urine": "blood_in_urine",
    "excessive thirst": "excessive_thirst", "very thirsty": "excessive_thirst",
    "increased hunger": "increased_hunger", "weight loss": "unexplained_weight_loss",
    "weight gain": "unexplained_weight_gain", "blurred vision": "blurred_vision",
    "light sensitivity": "light_sensitivity", "sound sensitivity": "sound_sensitivity",
    "dizziness": "dizziness", "dizzy": "dizziness", "chakkar": "dizziness",
    "cold hands": "cold_hands_feet", "cold intolerance": "cold_intolerance"
}

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def extract_local_nlp(user_text):
    cleaned = re.sub(r"[^a-z\s]", " ", user_text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    confirmed, denied = set(), set()

    for phrase in sorted(SYNONYM_MAP.keys(), key=len, reverse=True):
        if " " in phrase:
            match = re.search(r"\b" + re.escape(phrase) + r"\b", cleaned)
            if match:
                prefix = cleaned[max(0, match.start() - 18):match.start()]
                if any(neg in prefix.split() for neg in ["no", "not", "without", "nahi"]):
                    denied.add(SYNONYM_MAP[phrase])
                else:
                    confirmed.add(SYNONYM_MAP[phrase])

    tokens = word_tokenize(cleaned)
    for i, token in enumerate(tokens):
        if token in stop_words:
            continue
        lemma_n = lemmatizer.lemmatize(token, pos="n")
        lemma_v = lemmatizer.lemmatize(token, pos="v")
        for cand in (token, lemma_n, lemma_v):
            if cand in SYNONYM_MAP:
                window = tokens[max(0, i - 3):i]
                if any(neg in window for neg in ["no", "not", "without", "nahi"]):
                    denied.add(SYNONYM_MAP[cand])
                else:
                    confirmed.add(SYNONYM_MAP[cand])

    return confirmed, denied

# ------------------------------------------------------------------------------
# 3. GEMINI API NLU EXTRACTOR (Structured JSON Output Mapped to Canonical Keys)
# ------------------------------------------------------------------------------
class NLUResult(BaseModel):
    intent: Literal["symptoms", "greeting", "thanks", "help", "yes", "no", "unsure"] = Field(
        description="Primary communicative intent of the user message."
    )
    confirmed_symptoms: List[str] = Field(
        default_factory=list,
        description="Canonical symptom keys from the allowed vocabulary that the user HAS."
    )
    denied_symptoms: List[str] = Field(
        default_factory=list,
        description="Canonical symptom keys from the allowed vocabulary that the user explicitly DOES NOT have."
    )

def analyze_with_gemini(user_text, api_key, in_followup=False, current_question=""):
    """
    Uses Gemini API purely as a structured NLP parser to map natural English,
    Roman Urdu, typos, and negations to our predefined symptom vocabulary.
    """
    if not api_key or not api_key.strip():
        return None

    try:
        client = genai.Client(api_key=api_key.strip())
        vocab_str = ", ".join(ALL_VALID_SYMPTOMS)

        system_prompt = (
            "You are a clinical NLP entity extraction module for a rule-based medical chatbot. "
            "Your ONLY job is to classify intent and map user symptoms (in English, Roman Urdu, or mixed language) "
            "strictly to the allowed canonical symptom vocabulary.\n"
            f"ALLOWED SYMPTOM VOCABULARY: [{vocab_str}]\n\n"
            "Rules:\n"
            "1. Only output symptom keys that exist verbatim in ALLOWED SYMPTOM VOCABULARY.\n"
            "2. Put symptoms the user is experiencing into `confirmed_symptoms`.\n"
            "3. Put symptoms the user explicitly denies (e.g., 'no cough', 'khansi nahi hai') into `denied_symptoms`.\n"
            "4. Never invent diseases or medical advice; only extract entities and intent."
        )

        user_prompt = f"User message: {user_text}"
        if in_followup:
            user_prompt += (
                f"\nContext: The bot just asked this binary follow-up question: '{current_question}'. "
                "If the user is answering it affirmatively (e.g., yes, haan, ji, thora sa), set intent='yes'. "
                "If negatively (e.g., no, nahi, bilkul nahi), set intent='no'. "
                "If uncertain, set intent='unsure'. Also extract any extra symptoms mentioned."
            )

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=NLUResult,
                temperature=0.1,
            ),
        )

        data = json.loads(response.text)
        valid_set = set(ALL_VALID_SYMPTOMS)
        confirmed = {s for s in data.get("confirmed_symptoms", []) if s in valid_set}
        denied = {s for s in data.get("denied_symptoms", []) if s in valid_set}
        intent = data.get("intent", "symptoms")

        return {
            "intent": intent,
            "confirmed": confirmed,
            "denied": denied,
            "engine": "gemini"
        }
    except Exception:
        return None

# ------------------------------------------------------------------------------
# 4. DETERMINISTIC RULE-BASED MATCHING & SCORING ENGINE
# ------------------------------------------------------------------------------
def rank_conditions(confirmed_symptoms, denied_symptoms):
    results = []
    for disease, info in MEDICAL_KB.items():
        primary = set(info["primary_symptoms"])
        secondary = set(info["secondary_symptoms"])
        max_possible = (len(primary) * 2.0) + (len(secondary) * 1.0)

        score = 0.0
        matched = []
        for sym in confirmed_symptoms:
            if sym in primary:
                score += 2.0
                matched.append(sym)
            elif sym in secondary:
                score += 1.0
                matched.append(sym)

        for sym in denied_symptoms:
            if sym in primary or sym in secondary:
                score -= 0.5

        if score > 0:
            pct = min(round((score / max_possible) * 100, 1), 98.0)
            results.append({
                "disease": disease,
                "score": score,
                "match_percentage": pct,
                "matched_symptoms": matched,
                "tests": info["diagnostic_tests"]
            })

    results.sort(key=lambda x: (x["score"], x["match_percentage"]), reverse=True)
    return results

# ------------------------------------------------------------------------------
# 5. CONVERSATIONAL DIALOGUE MANAGER
# ------------------------------------------------------------------------------
WELCOME_TEXT = (
    "Hi! I'm **MediBot**, your hybrid symptom & diagnostic test assistant. 👋\n\n"
    "Describe your symptoms naturally in **English or Roman Urdu** "
    "(e.g., *\"Mujhe tez bukhar aur sar dard hai, lekin khansi nahi hai\"*), "
    "or tap one of the quick options below."
)

STARTER_CHIPS = [
    "🤒 Fever, chills & body ache",
    "🇵🇰 Tez bukhar aur sar dard (no cough)",
    "🔥 Burning urination & lower belly pain",
    "💛 Yellow eyes, nausea & dark urine"
]

CHIP_TO_PROMPT = {
    "🤒 Fever, chills & body ache": "I have fever, chills, and body ache",
    "🇵🇰 Tez bukhar aur sar dard (no cough)": "Mujhe tez bukhar aur sar dard hai lekin khansi nahi hai",
    "🔥 Burning urination & lower belly pain": "I have burning urination and lower abdominal pain",
    "💛 Yellow eyes, nausea & dark urine": "I have yellow eyes, nausea, and dark urine"
}

def fresh_state():
    return {
        "stage": "awaiting_symptoms",
        "confirmed": [],
        "denied": [],
        "questions": [],
        "q_index": 0
    }

def build_status_banner(api_key):
    if api_key and api_key.strip():
        status_html = '<p class="bot-status">● Hybrid Mode Active: Gemini NLU + 18-Disease Rule Engine</p>'
    else:
        status_html = '<p class="bot-status-local">● Local Mode Active: NLTK NLP + 18-Disease Rule Engine (Add API Key above for Gemini NLU)</p>'

    return f"""
    <div class="bot-title-wrap">
        <div class="bot-avatar">🩺</div>
        <div>
            <p class="bot-name">MediBot • Hybrid Symptom & Lab Test Assistant</p>
            {status_html}
        </div>
    </div>
    """

def get_chip_updates(stage):
    if stage == "followup":
        return (
            gr.update(value="✅ Yes", visible=True),
            gr.update(value="❌ No", visible=True),
            gr.update(value="🤷 Not sure", visible=True),
            gr.update(visible=False),
        )
    elif stage == "completed":
        return (
            gr.update(value="🔄 Check New Symptoms", visible=True),
            gr.update(value="➕ Add More Symptoms", visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
        )
    else:
        return (
            gr.update(value=STARTER_CHIPS[0], visible=True),
            gr.update(value=STARTER_CHIPS[1], visible=True),
            gr.update(value=STARTER_CHIPS[2], visible=True),
            gr.update(value=STARTER_CHIPS[3], visible=True),
        )

def build_diagnosis_message(confirmed, denied):
    ranked = rank_conditions(set(confirmed), set(denied))
    if not ranked:
        return (
            "I couldn't find a close match in my predefined knowledge base. "
            "Please visit a general physician for an in-person evaluation.\n\n"
            "Tap **Check New Symptoms** below whenever you'd like to try again."
        )

    lines = ["Here is what your symptoms point toward:\n"]
    for idx, item in enumerate(ranked[:2], start=1):
        matched_clean = ", ".join(s.replace("_", " ") for s in item["matched_symptoms"])
        lines.append(f"**{idx}. {item['disease']}** *(Rule Match Score: {item['match_percentage']}%)*")
        lines.append(f"• **Matching symptoms:** {matched_clean}")
        lines.append("• **Recommended lab tests:**")
        for test in item["tests"]:
            lines.append(f"  - 🧪 {test}")
        lines.append("")

    lines.append(
        "*Note: This is an informational rule-based screening tool, not a medical diagnosis. "
        "Please share these test suggestions with a licensed doctor.*"
    )
    return "\n".join(lines)

def handle_message(user_text, history, state, api_key):
    text = (user_text or "").strip()
    if not text:
        return "", history, state, *get_chip_updates(state["stage"])

    history = list(history)
    lower_text = text.lower()

    # Quick action controls
    if text == "🔄 Check New Symptoms" or lower_text in ["restart", "reset", "new", "start over"]:
        new_st = fresh_state()
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": "Sure! Tell me what symptoms you're experiencing now."})
        return "", history, new_st, *get_chip_updates(new_st["stage"])

    if text == "➕ Add More Symptoms":
        state["stage"] = "awaiting_symptoms"
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": "Go ahead — tell me any additional symptoms you've noticed."})
        return "", history, state, *get_chip_updates(state["stage"])

    actual_input = CHIP_TO_PROMPT.get(text, text)
    history.append({"role": "user", "content": actual_input})

    in_followup = state["stage"] == "followup"
    curr_q = state["questions"][state["q_index"]][1] if in_followup else ""

    # Run Gemini NLU first; seamlessly fall back to Local NLTK if no key / offline
    nlu = analyze_with_gemini(actual_input, api_key, in_followup=in_followup, current_question=curr_q)
    if nlu is None:
        conf_local, den_local = extract_local_nlp(actual_input)
        clean_low = re.sub(r"[^a-z\s]", "", lower_text).strip()
        if clean_low in {"hi", "hello", "hey", "salam", "assalam o alaikum", "assalamualaikum"}:
            intent_local = "greeting"
        elif clean_low in {"thanks", "thank you", "shukriya", "thx", "ok", "okay"}:
            intent_local = "thanks"
        elif "what diseases" in lower_text or clean_low == "help":
            intent_local = "help"
        elif clean_low in {"yes", "y", "yeah", "yep", "haan", "ji", "sure"}:
            intent_local = "yes"
        elif clean_low in {"no", "n", "nope", "nahi", "na"}:
            intent_local = "no"
        elif clean_low in {"not sure", "unsure", "skip", "dont know", "maybe"}:
            intent_local = "unsure"
        else:
            intent_local = "symptoms"
        nlu = {"intent": intent_local, "confirmed": conf_local, "denied": den_local, "engine": "local"}

    # Handle small talk when no symptoms were extracted
    if not nlu["confirmed"] and not nlu["denied"] and not in_followup:
        if nlu["intent"] == "greeting":
            reply = "Hello! 👋 How are you feeling today? Describe your symptoms in English or Roman Urdu, and I'll help narrow down possible conditions and lab tests."
            history.append({"role": "assistant", "content": reply})
            return "", history, state, *get_chip_updates(state["stage"])
        if nlu["intent"] == "thanks":
            reply = "You're welcome! Take care of yourself. Let me know if you want to check any other symptoms."
            history.append({"role": "assistant", "content": reply})
            return "", history, state, *get_chip_updates(state["stage"])
        if nlu["intent"] == "help":
            disease_list = ", ".join(MEDICAL_KB.keys())
            reply = f"I can screen symptoms and recommend lab tests for **{len(MEDICAL_KB)} predefined conditions**:\n\n{disease_list}."
            history.append({"role": "assistant", "content": reply})
            return "", history, state, *get_chip_updates(state["stage"])

    # Stage 1: Initial / Additional Symptom Extraction
    if state["stage"] in ["awaiting_symptoms", "completed"]:
        if state["stage"] == "completed":
            state = fresh_state()

        if not nlu["confirmed"]:
            reply = (
                "I couldn't spot specific medical symptoms in that message. "
                "Try describing things like **fever, cough, headache, stomach pain, "
                "burning urination, dizziness, yellow eyes, or fatigue**."
            )
            history.append({"role": "assistant", "content": reply})
            return "", history, state, *get_chip_updates(state["stage"])

        confirmed_set = (set(state["confirmed"]) | nlu["confirmed"]) - nlu["denied"]
        denied_set = (set(state["denied"]) | nlu["denied"]) - confirmed_set
        state["confirmed"] = sorted(list(confirmed_set))
        state["denied"] = sorted(list(denied_set))

        candidates = rank_conditions(confirmed_set, denied_set)
        seen = confirmed_set | denied_set
        followup_queue = []

        for cand in candidates[:3]:
            for sym_key, q_text in MEDICAL_KB[cand["disease"]]["followup_questions"].items():
                if sym_key not in seen and len(followup_queue) < 3:
                    seen.add(sym_key)
                    followup_queue.append((sym_key, q_text))

        noted = ", ".join(s.replace("_", " ") for s in sorted(list(nlu["confirmed"])))
        ruled_out_note = ""
        if nlu["denied"]:
            ro = ", ".join(s.replace("_", " ") for s in sorted(list(nlu["denied"])))
            ruled_out_note = f" *(and noted no **{ro}**)*"

        if followup_queue:
            state["stage"] = "followup"
            state["questions"] = followup_queue
            state["q_index"] = 0
            reply = (
                f"Got it — I noted **{noted}**{ruled_out_note}.\n\n"
                f"Just {len(followup_queue)} quick question(s) to narrow this down:\n"
                f"**1.** {followup_queue[0][1]}"
            )
        else:
            state["stage"] = "completed"
            reply = f"Got it — I noted **{noted}**{ruled_out_note}.\n\n" + build_diagnosis_message(state["confirmed"], state["denied"])

        history.append({"role": "assistant", "content": reply})
        return "", history, state, *get_chip_updates(state["stage"])

    # Stage 2: Follow-up Question Loop
    elif state["stage"] == "followup":
        sym_key, curr_q = state["questions"][state["q_index"]]

        # Merge any extra symptoms mentioned alongside the answer
        if nlu["confirmed"]:
            state["confirmed"] = sorted(list(set(state["confirmed"]) | nlu["confirmed"]))
        if nlu["denied"]:
            state["denied"] = sorted(list(set(state["denied"]) | nlu["denied"]))

        if nlu["intent"] == "yes":
            if sym_key not in state["confirmed"]:
                state["confirmed"].append(sym_key)
        elif nlu["intent"] == "no":
            if sym_key not in state["denied"]:
                state["denied"].append(sym_key)
        elif nlu["intent"] == "unsure":
            pass
        else:
            reply = f"Please tap **Yes**, **No**, or **Not sure** below (or reply in your own words):\n\n**{state['q_index'] + 1}.** {curr_q}"
            history.append({"role": "assistant", "content": reply})
            return "", history, state, *get_chip_updates(state["stage"])

        state["q_index"] += 1
        if state["q_index"] < len(state["questions"]):
            next_q = state["questions"][state["q_index"]][1]
            reply = f"**{state['q_index'] + 1}.** {next_q}"
        else:
            state["stage"] = "completed"
            reply = build_diagnosis_message(state["confirmed"], state["denied"])

        history.append({"role": "assistant", "content": reply})
        return "", history, state, *get_chip_updates(state["stage"])

def on_chip_click(chip_idx, history, state, api_key):
    stage = state["stage"]
    if stage == "followup":
        labels = ["✅ Yes", "❌ No", "🤷 Not sure", ""]
    elif stage == "completed":
        labels = ["🔄 Check New Symptoms", "➕ Add More Symptoms", "", ""]
    else:
        labels = STARTER_CHIPS
    return handle_message(labels[chip_idx], history, state, api_key)

def restart_all():
    st = fresh_state()
    init_hist = [{"role": "assistant", "content": WELCOME_TEXT}]
    return "", init_hist, st, *get_chip_updates(st["stage"])

# ------------------------------------------------------------------------------
# 6. CLEAN MESSENGER UI WITH OPTIONAL API KEY SETUP BAR
# ------------------------------------------------------------------------------
CHAT_CSS = """
.gradio-container {
    max-width: 780px !important;
    margin: 0 auto !important;
    padding-top: 10px !important;
}
.bot-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px 16px 0 0;
    padding: 14px 20px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.bot-title-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
}
.bot-avatar {
    width: 40px;
    height: 40px;
    border-radius: 50%;
    background: #e0f2fe;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
}
.bot-name {
    font-size: 16px;
    font-weight: 700;
    color: #0f172a;
    margin: 0;
}
.bot-status {
    font-size: 12px;
    color: #16a34a;
    margin: 2px 0 0 0;
    font-weight: 600;
}
.bot-status-local {
    font-size: 12px;
    color: #0284c7;
    margin: 2px 0 0 0;
    font-weight: 500;
}
.quick-chip button {
    border-radius: 999px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}
"""

blocks_kwargs = {}
if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
    blocks_kwargs["theme"] = gr.themes.Soft(primary_hue="sky", neutral_hue="slate")
if "css" in inspect.signature(gr.Blocks.__init__).parameters:
    blocks_kwargs["css"] = CHAT_CSS

with gr.Blocks(**blocks_kwargs) as demo:
    app_state = gr.State(fresh_state())

    with gr.Accordion("🔑 Gemini API Key Setup (Optional — Leave blank for Local NLP Fallback)", open=not bool(DEFAULT_API_KEY)):
        with gr.Row():
            api_key_input = gr.Textbox(
                value=DEFAULT_API_KEY,
                placeholder="Paste your Google AI Studio Gemini API Key (AIzaSy...)...",
                type="password",
                show_label=False,
                scale=5,
                container=False
            )
            apply_key_btn = gr.Button("Activate Gemini NLU", variant="primary", scale=1)

    with gr.Row(elem_classes="bot-topbar"):
        header_html = gr.HTML(value=build_status_banner(DEFAULT_API_KEY))
        new_chat_btn = gr.Button("🔄 New Chat", size="sm", variant="secondary", scale=0)

    chatbot_kwargs = {
        "height": 450,
        "show_label": False,
        "avatar_images": (None, "https://cdn-icons-png.flaticon.com/512/3774/3774299.png")
    }
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
        chatbot_kwargs["type"] = "messages"

    chatbot = gr.Chatbot(
        value=[{"role": "assistant", "content": WELCOME_TEXT}],
        **chatbot_kwargs
    )

    with gr.Row(elem_classes="quick-chip"):
        chip_0 = gr.Button(STARTER_CHIPS[0], size="sm", variant="secondary")
        chip_1 = gr.Button(STARTER_CHIPS[1], size="sm", variant="secondary")
        chip_2 = gr.Button(STARTER_CHIPS[2], size="sm", variant="secondary")
        chip_3 = gr.Button(STARTER_CHIPS[3], size="sm", variant="secondary")

    with gr.Row():
        msg_input = gr.Textbox(
            placeholder="Message MediBot in English or Roman Urdu...",
            show_label=False,
            scale=6,
            container=False,
            autofocus=True
        )
        send_btn = gr.Button("Send", variant="primary", scale=1)

    outputs_list = [msg_input, chatbot, app_state, chip_0, chip_1, chip_2, chip_3]

    apply_key_btn.click(build_status_banner, [api_key_input], [header_html])
    api_key_input.submit(build_status_banner, [api_key_input], [header_html])

    msg_input.submit(handle_message, [msg_input, chatbot, app_state, api_key_input], outputs_list)
    send_btn.click(handle_message, [msg_input, chatbot, app_state, api_key_input], outputs_list)
    new_chat_btn.click(restart_all, outputs=outputs_list)

    chip_0.click(lambda h, s, k: on_chip_click(0, h, s, k), [chatbot, app_state, api_key_input], outputs_list)
    chip_1.click(lambda h, s, k: on_chip_click(1, h, s, k), [chatbot, app_state, api_key_input], outputs_list)
    chip_2.click(lambda h, s, k: on_chip_click(2, h, s, k), [chatbot, app_state, api_key_input], outputs_list)
    chip_3.click(lambda h, s, k: on_chip_click(3, h, s, k), [chatbot, app_state, api_key_input], outputs_list)

launch_kwargs = {"share": True, "debug": False}
if "theme" in inspect.signature(demo.launch).parameters:
    launch_kwargs["theme"] = gr.themes.Soft(primary_hue="sky", neutral_hue="slate")
if "css" in inspect.signature(demo.launch).parameters:
    launch_kwargs["css"] = CHAT_CSS

demo.launch(**launch_kwargs)