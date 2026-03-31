import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
from datetime import datetime
from io import BytesIO
from langchain_cerebras import ChatCerebras
import markdown
from weasyprint import HTML
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.tools import tool, ToolRuntime
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from google import genai
import numpy as np
from jinja2 import Environment, FileSystemLoader
from dotenv import load_dotenv

load_dotenv()

# --- Configurações Globais ---
GEMINI_EMBEDD = True
COLLECTION_NAME = "Tide"
MODEL_NAME = "gemini-2.5-flash-lite"

env = Environment(loader=FileSystemLoader('templates'))

# --- SINGLETONS (Gerenciadores de Conexão) ---

# Variáveis globais privadas para armazenar as instâncias
_qdrant_instance = None
_embedding_instance = None
_llm_instance = None

def get_qdrant_client():
    """Retorna a instância única do Qdrant Client."""
    global _qdrant_instance
    if _qdrant_instance is None:
        print("[SISTEMA] Iniciando conexão com Qdrant...")
        _qdrant_instance = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY")
        )
    return _qdrant_instance

def get_embedding_model():
    """Retorna a instância única do modelo de Embedding (Gemini ou Local)."""
    global _embedding_instance
    if _embedding_instance is None:
        print(f"[SISTEMA] Carregando modelo de embedding ({'Gemini' if GEMINI_EMBEDD else 'Local'})...")
        if GEMINI_EMBEDD:
            # Cliente do Google GenAI
            _embedding_instance = genai.Client(api_key=os.getenv("GOOGLE_GENAI_API_KEY"))
        else:
            # Modelo SentenceTransformer
            EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
            _embedding_instance = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_instance

def get_llm():
    """Retorna a instância única do LLM."""
    global _llm_instance
    if _llm_instance is None:
        # print("[SISTEMA] Iniciando LLM Gemini...")
        # _llm_instance = ChatGoogleGenerativeAI(
        #     api_key=os.getenv("GOOGLE_API_KEY"),
        #     model=MODEL_NAME,
        #     temperature=0,
        #     max_tokens=2048,
        #     timeout=None,
        #     max_retries=1,           
        # )
        _llm_instance = ChatCerebras(
        temperature=0,
        model_name="gpt-oss-120b",
        api_key= os.getenv("CEREBRAS_API_KEY"),
        max_retries=3,
        timeout=None
    )

    return _llm_instance


# --- Funções Auxiliares ---

def normalize(vec):
    v = np.array(vec)
    norm = np.linalg.norm(v)
    if norm == 0:
        return v.tolist()
    return (v / norm).tolist()

def get_embedding(text: str):
    """Gera o embedding usando a instância Singleton."""
    model = get_embedding_model()
    
    if GEMINI_EMBEDD:
        # 1. Inicializa o gerador de embeddings nativo
        embeddings_model = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            task_type="retrieval_query"
        )
        
        # 2. Gera o vetor da pergunta de forma segura
        vetor = embeddings_model.embed_query(text)
        
        # 3. Retorna o vetor normalizado, conforme sua lógica original
        return normalize(vetor)
        
    else:
        return model.encode(text).tolist()
# --- Ferramentas (Tools) ---

@tool
def retrieve_information(query: str) -> str:
    """Retorna documentos com informacoes confiaveis e relevantes sobre aspectos da menopausa.
    Esta ferramenta é útil para obter informações detalhadas sobre sintomas, tratamentos,
    impacto na saúde mental, dicas de estilo de vida e outros tópicos relacionados à saúde da mulher durante a menopausa.
    Args:
        query (str): A consulta sobre a qual recuperar informações.
        
    Returns:
        str: Documentos informativos relevantes formatados sobre sua consulta.
    """
    
    print(f"[DEBUG] Iniciando busca direta para: {query}")

    try:
        embedding = get_embedding(query)
        client = get_qdrant_client()

        # Busca no Qdrant
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=embedding,
            limit=4 
        )
        
        if not results.points:
            return "⚠️ Nenhum documento relevante encontrado na base de dados."

        # Formatação dos resultados
        formatted_docs = []
        for idx, point in enumerate(results.points, 1):
            texto = point.payload.get('texto', '[Texto não disponível]')
            fonte = point.payload.get('fonte', '[Fonte não disponível]')
            
            doc_str = (
                f"📄 DOCUMENTO {idx}:\n"
                f"{texto}\n\n"
                f"🔗 FONTE: {fonte}\n"
                f"{'-'*80}"
            )
            formatted_docs.append(doc_str)

        final_response = (
            f"\n{'='*80}\n"
            f"📚 DOCUMENTOS RECUPERADOS PARA: '{query}'\n"
            f"{'='*80}\n"
            f"{'\n'.join(formatted_docs)}\n"
            f"{'='*80}\n"
            f"⚠️ IMPORTANTE: Sempre cite a fonte (link) das informações utilizadas.\n"
        )
        
        return final_response

    except Exception as e:
        error_msg = f"[ERROR] Falha na busca vetorial: {str(e)}"
        print(error_msg)
        return "Desculpe, ocorreu um erro técnico ao buscar os documentos."


TOOLS_CHAT = [
    retrieve_information
]