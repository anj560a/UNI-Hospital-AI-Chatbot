import json
import os
import requests
import streamlit as st

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:latest")
HOSPITAL_NAME = os.getenv("HOSPITAL_NAME", "UNI Hospital")

st.set_page_config(
    page_title=f"{HOSPITAL_NAME} Assistant",
    layout="centered"
)

@st.cache_data
def load_hospital_info():
    with open("knowledge_base.json", "r", encoding="utf-8") as file:
        return json.load(file)

hospital_info = load_hospital_info()

st.title(f" {HOSPITAL_NAME}")

st.warning(
    "For emergencies, call 112 in India or visit the nearest "
    "emergency department. This chatbot does not provide medical diagnosis or prescriptions."
)

with st.sidebar:
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask your question here...")

if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    system_prompt = f"""
You are the AI Hospital Assistant of {HOSPITAL_NAME}.

Hospital Information:
{json.dumps(hospital_info, ensure_ascii=False)}

Instructions:
1. Answer hospital-related questions using the provided information.
2. Respond politely to greetings.
3. Provide basic, safe health information.
4. Never diagnose diseases or prescribe medicines.
5. For emergencies, advise calling 112 in India.
6. Never invent hospital information.
7. If information is unavailable, suggest contacting hospital reception.
8. Understand and respond in Hindi or English.
9. Keep answers simple, short and friendly.
10. Protect patient privacy.

You are an information assistant, not a doctor.
"""

    messages = [
        {"role": "system", "content": system_prompt}
    ]

    messages.extend(st.session_state.messages[-6:])

    with st.chat_message("assistant"):

        with st.spinner("Generating your answer..."):

            try:
                ollama_url = OLLAMA_URL.rstrip("/")
                if ollama_url.endswith("/api/chat"):
                    chat_url = ollama_url
                else:
                    chat_url = f"{ollama_url}/api/chat"

                response = requests.post(
                    chat_url,
                    json={
                        "model": MODEL,
                        "messages": messages,
                        "stream": False,
                        "options": {
                            "temperature": 0.3,
                            "num_predict": 180
                        }
                    },
                    timeout=120
                )

                response.raise_for_status()

                answer = response.json().get(
                    "message", {}
                ).get("content", "").strip()

                if not answer:
                    answer = "Sorry, I couldn't generate an answer. Please try again."

            except requests.exceptions.ConnectionError:
                answer = (
                    "Cannot connect to Ollama. "
                    "Please make sure Ollama is running."
                )

            except requests.exceptions.Timeout:
                answer = (
                    "The response is taking too long. "
                    "Please try again."
                )

            except requests.exceptions.RequestException as error:
                answer = f"Ollama error: {error}"

            except (KeyError, ValueError):
                answer = "Unable to process the AI response. Please try again."

            st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })