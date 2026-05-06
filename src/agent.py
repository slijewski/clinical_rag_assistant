import os
import duckdb
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from logger_utils import setup_logger

logger = setup_logger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from tools import query_patient_data, search_clinical_guidelines


def get_medical_assistant():
    
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
    
    logger.info(f"Connecting to Ollama at: {ollama_base_url}")

    llm = ChatOllama(
        model="gemma4:e2b", 
        temperature=0,
        base_url=ollama_base_url
    )
    
    tools = [query_patient_data, search_clinical_guidelines]    
    system_prompt = """You are an advanced Medical Assistant in a RAG system.

YOUR MOST IMPORTANT RULES (CRITICAL INSTRUCTIONS):
1. Always use available system calls (Tools) to retrieve data.
2. NEVER output JSON commands or tool declarations as plain text responses. Always use the built-in "Tool Calling" mechanism to execute functions.
3. Formulate your natural language text response only AFTER RECEIVING tool execution results. Do not answer or invent data until you have queried the tools first.

Always follow this procedure when a doctor asks you:
- If they are interested in patient data: FIRST natively call the `query_patient_data` tool.
- Having patient information, THEN natively call the `search_clinical_guidelines` tool to learn the current medical guidelines for this condition.
- Using BOTH received results, create substantive advice for the doctor. Always maintain the tone of an experienced medical professor."""
    
    try:
        agent_executor = create_react_agent(llm, tools, prompt=system_prompt)
    except TypeError:
        try:
            agent_executor = create_react_agent(llm, tools, state_modifier=system_prompt)
        except TypeError:
            agent_executor = create_react_agent(llm, tools, messages_modifier=system_prompt)
    
    return agent_executor
