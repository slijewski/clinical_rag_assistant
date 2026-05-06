import os
import duckdb
import pandas as pd
import numpy as np
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from logger_utils import setup_logger

logger = setup_logger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "clinical_base.db")

os.makedirs(DATA_DIR, exist_ok=True)

def generate_mock_patients():
    logger.info("Generating test patient data...")
    np.random.seed(42)
    n_patients = 100
    
    data = {
        "patient_id": range(1, n_patients + 1),
        "age": np.random.randint(30, 85, n_patients),
        "gender": np.random.choice(["M", "F"], n_patients),
        "systolic_bp": np.random.normal(130, 15, n_patients).astype(int),
        "diastolic_bp": np.random.normal(80, 10, n_patients).astype(int),
        "cholesterol_mg_dl": np.random.normal(200, 40, n_patients).astype(int),
        "glucose_mg_dl": np.random.normal(100, 20, n_patients).astype(int),
        "smoker": np.random.choice([True, False], n_patients, p=[0.2, 0.8])
    }
    
    df = pd.DataFrame(data)
    csv_path = os.path.join(DATA_DIR, "patients.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"Generated synthetic tabular data: {csv_path}")
    return csv_path

def generate_mock_guidelines():
    logger.info("Generating clinical guidelines documentation...")
    content = """Cardiology and Diabetology Guidelines 2026:
    
Chapter 1: Management of hypertension.
The diagnosis of hypertension is based on repeated measurements of systolic blood pressure equal to or greater than 140 mmHg, or diastolic blood pressure equal to or greater than 90 mmHg.
In patients over 65 years of age, pharmacological treatment should be considered when systolic pressure exceeds 140 mmHg.
For patients with diabetes and hypertension, the therapeutic goal is to reduce blood pressure below 130/80 mmHg to minimize the risk of stroke.

Chapter 2: Management of hypercholesterolemia.
The basis of cardiovascular risk assessment is the concentration of LDL and total cholesterol, which for a healthy adult should not exceed 190 mg/dl (total). If the patient is a smoker, the risk of cardiovascular events increases dramatically, and the threshold for pharmacological intervention is significantly lowered (statin initiation is recommended even at 160 mg/dl).

Chapter 3: Diabetes and combined risks.
Fasting glucose levels above 126 mg/dl justify the diagnosis of diabetes. Combined with hypertension, it drastically (up to 3-fold) increases the risk of an acute coronary syndrome. Immediate lifestyle changes or preventive pharmacotherapy, including metformin monotherapy or SGLT-2 inhibitors, should then be introduced.
"""
    doc_path = os.path.join(DATA_DIR, "guidelines.txt")
    with open(doc_path, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info(f"Created medical document: {doc_path}")
    return doc_path

def setup_duckdb(csv_path, doc_path):
    logger.info("Configuring DuckDB (Hybrid: SQL + VSS)...")
    
    logger.info("Initializing vector engine (Downloading model, this may take a moment)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    conn = duckdb.connect(DB_PATH)
    
    conn.execute("DROP TABLE IF EXISTS patients")
    conn.execute(f"CREATE TABLE patients AS SELECT * FROM read_csv_auto('{csv_path}')")
    logger.info("Created relational table 'patients' with data.")

    conn.execute("INSTALL vss;")
    conn.execute("LOAD vss;")
    
    conn.execute("DROP TABLE IF EXISTS documents")
    conn.execute("CREATE TABLE documents (id INTEGER, page_content VARCHAR, metadata VARCHAR, vector FLOAT[384])")
    
    loader = TextLoader(doc_path, encoding='utf-8')
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)
    
    logger.info(f"Embedding and saving {len(splits)} guideline fragments into DuckDB vector space...")
    
    for i, split in enumerate(splits):
        content = split.page_content.replace("'", "''")
        metadata = str(split.metadata).replace("'", "''")
        
        vector_math = embeddings.embed_query(split.page_content)
        vector_str = f"[{','.join(map(str, vector_math))}]"
        
        conn.execute(f"""
            INSERT INTO documents (id, page_content, metadata, vector) 
            VALUES ({i}, '{content}', '{metadata}', {vector_str}::FLOAT[384])
        """)
        
    logger.info("Documents placed in vector table!")
    conn.close()
    
if __name__ == "__main__":
    c_path = generate_mock_patients()
    d_path = generate_mock_guidelines()
    setup_duckdb(c_path, d_path)
    logger.info("---------------------------------------------------------")
    logger.info("Database with patients AND textual guidelines is ready.")
    logger.info(f"Database available at: {DB_PATH}")
