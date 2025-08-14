import streamlit as st
from PIL import Image
import easyocr
import requests
import tempfile
import os
import json
from transformers import AutoTokenizer, AutoModelForCausalLM

# 🔐 Hugging Face API key
HF_TOKEN = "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"
os.environ["HF_TOKEN"] = HF_TOKEN

# 📍 Location detection
def get_user_location():
    try:
        response = requests.get("https://ipinfo.io/json")
        data = response.json()
        city = data.get("city", "Unknown")
        region = data.get("region", "")
        country = data.get("country", "")
        return f"{city}, {region}, {country}"
    except:
        return "Location unavailable"
# 🧠 Load IBM Granite model
@st.cache_resource
def load_model():
    model_id = "ibm-granite/granite-3.3-2b-instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(model_id, token=HF_TOKEN)
    return tokenizer, model

tokenizer, model = load_model()

# 📖 Load EasyOCR reader
@st.cache_resource
def load_ocr():
    return easyocr.Reader(['en'])

reader = load_ocr()

# 🌐 Streamlit UI
st.set_page_config(page_title="AI Prescription Verifier", layout="wide")

# --- Sidebar Branding ---
with st.sidebar:
    st.markdown("## 🧠 AI Prescription Verifier")
    logo_path = "C:/Users/pragn/OneDrive/Desktop/hackathon/your_logo.png"
    try:
        logo = Image.open(logo_path)
        st.image(logo, width=180)
    except Exception as e:
        st.error(f"Logo not found: {e}")
    st.markdown("---")
    st.markdown("Built for Hackathon 2025 🚀")

# --- Header ---
st.title("Welcome to the AI Prescription Verifier")
st.markdown("""
Upload a prescription image. The AI will extract drug details, detect interactions, recommend age-specific dosages, and suggest safer alternatives.
""")

# 📍 Show location
location = get_user_location()
st.markdown(f"📍 **Detected Location:** {location}")

# --- Upload Section ---
st.header("📤 Upload Prescription")
uploaded_file = st.file_uploader("Choose an image file", type=["png", "jpg", "jpeg"])
submit = st.button("Analyze Prescription")

# 💬 System prompt
system_prompt = (
    "You are a medical assistant. From the raw prescription text, extract:\n"
    "- Drug details (name, dosage, frequency)\n"
    "- Patient age\n"
    "- Harmful drug interactions\n"
    "- Age-specific dosage recommendations\n"
    "- Safer alternative medications\n"
    "Respond in structured JSON format with keys: drug_details, age, interactions, dosage_recommendations, alternatives."
)

# 🚀 Process image and generate response
if submit and uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    st.image(uploaded_file, caption="Uploaded Prescription", use_column_width=True)

 # 🧾 OCR extraction
    with st.spinner("Extracting text from image..."):
        result = reader.readtext(tmp_path, detail=0)
        extracted_text = " ".join(result)

    st.subheader("📝 Extracted Text")
    st.markdown(f"```\n{extracted_text}\n```")

    # 🧠 AI analysis
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Location: {location}\nPrescription: {extracted_text}"}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

outputs = model.generate(
        **inputs,
        max_new_tokens=400,
        temperature=0.5,
        top_p=0.9,
        do_sample=True
    )

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

    # 🧪 Try parsing JSON
    try:
        parsed = json.loads(response)

        st.subheader("🧠 Extracted Drug Details")
        st.json(parsed.get("drug_details", {}))

        st.subheader("👤 Patient Age")
        st.write(parsed.get("age", "Not found"))

        st.subheader("⚠️ Interaction Warnings")
        st.json(parsed.get("interactions", {}))

        st.subheader("📊 Age-Specific Dosage")
        st.json(parsed.get("dosage_recommendations", {}))

        st.subheader("💊 Alternative Suggestions")
        st.json(parsed.get("alternatives", {}))
except Exception as e:
        st.error("Could not parse structured response. Here's the raw output:")
        st.markdown(f"```\n{response}\n```")

# --- Footer ---
st.markdown("---")
st.markdown("© 2025 Pragna | Powered by Streamlit, Hugging Face, IBM Granite")
