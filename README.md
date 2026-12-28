# University Knowledge Assistant

A Streamlit app that indexes uploaded PDFs and answers questions using Groq,
with citations to the source files and pages.

## Setup

Install the dependencies:

```bash
pip install -r requirements.txt
```

Set the following Streamlit secrets in `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your-groq-api-key"
APP_PASSCODE = "your-app-passcode"
```

Then start the app:

```bash
streamlit run app.py
```
