import streamlit as st
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from agent import get_medical_assistant
from logger_utils import setup_logger

logger = setup_logger(__name__)
logger.info("Starting Clinical AI Assistant...")

st.set_page_config(page_title="RAG Clinical Assistant", page_icon="🏥", layout="wide")

st.markdown("""
<style>
.med-title { font-family: 'Inter', sans-serif; color: #2C3E50; }
.med-box { background-color: #E8F8F5; padding: 20px; border-radius: 10px; border-left: 5px solid #1ABC9C; margin-bottom: 20px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="med-title">🏥 Local Clinical AI Assistant</h1>', unsafe_allow_html=True)
st.markdown('<div class="med-box"><strong>Private Decision Support System</strong><br>Hybrid Architecture: DuckDB (SQL + VSS Vector Search) & LangChain Components powered by Ollama/gemma4:e2b model in a Multi-Agent architecture. No sensitive data is sent outside.</div>', unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent" not in st.session_state:
    st.session_state.agent = get_medical_assistant()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_query = st.chat_input("E.g.: Give me the cholesterol and risk for patient id=12, and then consult it with the guidelines.")

if user_query:
    st.chat_message("user").write(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    with st.chat_message("assistant"):
        with st.spinner("Searching and combining systems (SQL + Semantic RAG)..."):
            try:
                response = st.session_state.agent.invoke({"messages": [("user", user_query)]})
                output = response["messages"][-1].content
            except Exception as e:
                output = f"**AI Error / Server Refusal:** Ensure you have downloaded the Ollama package and the model is running. Technical error: {str(e)}"
            
            st.write(output)
            st.session_state.messages.append({"role": "assistant", "content": output})
