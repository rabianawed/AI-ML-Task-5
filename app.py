# Streamlit interface for the fine-tuned Mental Health Support Chatbot.
# Run with:  streamlit run app.py
# (Run this notebook first so the model exists at ./mental_health_chatbot_model)

import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_DIR = "./mental_health_chatbot_model"

CRISIS_KEYWORDS = [
    "suicide", "kill myself", "end my life", "want to die",
    "self harm", "self-harm", "hurt myself", "no reason to live",
    "can't go on", "cant go on", "not worth living", "better off dead",
]

PERSONA_HEADER = "You are a caring, supportive listener who responds with patience and warmth."


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device


def safety_check(user_text):
    text = user_text.lower()
    if any(keyword in text for keyword in CRISIS_KEYWORDS):
        return (
            "I'm really glad you told me, and I'm sorry you're going through something this heavy. "
            "I'm not equipped to keep you safe on my own, so please reach out right now to a crisis line "
            "or emergency services in your country, or go to your nearest emergency room. A directory of "
            "helplines by country is available at https://findahelpline.com. You don't have to carry this alone."
        )
    return None


def generate_response(tokenizer, model, device, user_text, max_new_tokens=80):
    safe_response = safety_check(user_text)
    if safe_response:
        return safe_response

    prompt = f"{PERSONA_HEADER}\nUser: {user_text}\nAssistant:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.3,
        no_repeat_ngram_size=3,
        pad_token_id=tokenizer.eos_token_id,
    )
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    reply = full_text[len(prompt):].strip().split("User:")[0].strip()
    disclaimer = "\n\n(I'm an AI for general emotional support, not a therapist. For ongoing struggles, please consider talking to a mental health professional.)"
    return reply + disclaimer


st.title("Mental Health Support Chatbot")
st.caption("A fine-tuned DistilGPT2 model offering gentle, supportive responses. Not a replacement for professional care.")

if "history" not in st.session_state:
    st.session_state.history = []

tokenizer, model, device = load_model()

for role, message in st.session_state.history:
    with st.chat_message(role):
        st.write(message)

user_input = st.chat_input("What's on your mind?")

if user_input:
    st.session_state.history.append(("user", user_input))
    with st.chat_message("user"):
        st.write(user_input)

    reply = generate_response(tokenizer, model, device, user_input)
    st.session_state.history.append(("assistant", reply))
    with st.chat_message("assistant"):
        st.write(reply)
