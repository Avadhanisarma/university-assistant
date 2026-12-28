import os
from io import BytesIO

import streamlit as st
from groq import Groq
from pypdf import PdfReader

MODEL = "llama-3.3-70b-versatile"

st.set_page_config(page_title="University Assistant", page_icon="🎓")
st.title("🎓 University Assistant")
st.caption("Ask questions and optionally upload a PDF to use as reference material.")

api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
if not api_key:
    st.info("Add a Groq API key as `GROQ_API_KEY` in your environment or Streamlit secrets to get started.")

uploaded_pdf = st.file_uploader("Upload a PDF (optional)", type="pdf")
document_text = ""
if uploaded_pdf:
    try:
        reader = PdfReader(BytesIO(uploaded_pdf.getvalue()))
        document_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        if document_text.strip():
            st.success(f"Loaded {len(reader.pages)} pages from {uploaded_pdf.name}.")
        else:
            st.warning("No extractable text was found in this PDF.")
    except Exception as exc:
        st.error(f"Could not read the PDF: {exc}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("What would you like to know?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if not api_key:
        st.warning("Set `GROQ_API_KEY` before sending a question.")
    else:
        context = document_text[:12000]
        system_prompt = "You are a helpful university assistant. Give clear, accurate answers."
        if context:
            system_prompt += " Use the provided document when relevant; say when it does not contain the answer.\n\nDocument:\n" + context

        try:
            client = Groq(api_key=api_key)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = client.chat.completions.create(
                        model=MODEL,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            *st.session_state.messages,
                        ],
                    )
                    answer = response.choices[0].message.content or "I couldn't generate a response."
                    st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as exc:
            st.error(f"The request failed: {exc}")
