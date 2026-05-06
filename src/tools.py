import os
import duckdb
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from logger_utils import setup_logger

logger = setup_logger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "clinical_base.db")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@tool
def query_patient_data(sql_query: str) -> str:
    """Use this tool to query the structured patient database.
    The database is a relational DuckDB containing a `patients` table with columns:
    patient_id, age, gender, systolic_bp, diastolic_bp, cholesterol_mg_dl, glucose_mg_dl, smoker.
    Pass a valid SQL query as the tool parameter, e.g.: 'SELECT * FROM patients WHERE patient_id=12;'
    Returns text result from the database.
    """
    try:
        conn = duckdb.connect(DB_PATH, read_only=True)
        result = conn.execute(sql_query).df()
        conn.close()
        if result.empty:
            return "No data for this patient or invalid query."
        return result.to_string(index=False)
    except Exception as e:
        logger.error(f"SQL execution error: {str(e)}")
        return f"SQL execution error: {str(e)}"

@tool
def search_clinical_guidelines(query: str) -> str:
    """Use this tool to search CLINICAL / MEDICAL GUIDELINES.
    Enter a conceptual query here directly, e.g., "cholesterol level for smoking patients with hypertension".
    This performs a Semantic Vector Search over PDF texts in DuckDB.
    """
    try:
        conn = duckdb.connect(DB_PATH, read_only=True)
        conn.execute("INSTALL vss; LOAD vss;")
        
        vector = embeddings.embed_query(query)
        vector_str = f"[{','.join(map(str, vector))}]"
        
        sql = f"""
            SELECT page_content, list_cosine_similarity(vector, {vector_str}::FLOAT[384]) as similarity
            FROM documents
            ORDER BY similarity DESC
            LIMIT 2;
        """
        results = conn.execute(sql).fetchall()
        conn.close()
        
        if not results:
            return "No matching guidelines."
            
        docs = [f"Guideline excerpt [{i+1}] (relevance: {row[1]:.2f}):\n{row[0]}" for i, row in enumerate(results)]
        return "\n\n".join(docs)
    except Exception as e:
        logger.error(f"DuckDB vector engine error: {str(e)}")
        return f"DuckDB vector engine error: {str(e)}"
