import json
import time
from pathlib import Path
from tqdm import tqdm
import os
import numpy as np

from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.http import models
from dotenv import load_dotenv

load_dotenv()


# ==== CONFIGURAÇÕES ====

CHUNKS_PATH = Path("index/files/doc_chunks.jsonl")
# NOVO: Arquivo que vai salvar o seu progresso localmente
BACKUP_PATH = Path("index/files/embeddings_backup.jsonl") 
COLLECTION_NAME = "Tide"

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GOOGLE_GENAI_API_KEY = os.getenv("GOOGLE_GENAI_API_KEY")

EMBED_DIM = 3072 


# ==== FUNÇÃO DE NORMALIZAÇÃO ====

def normalize(vec):
    v = np.array(vec)
    norm = np.linalg.norm(v)
    if norm == 0:
        return v.tolist()
    return (v / norm).tolist()


# ==== 1. Carregar todos os chunks originais ====

print("🔹 Carregando chunks...")
chunks = []
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        chunks.append(json.loads(line))

print(f"✅ {len(chunks)} chunks originais encontrados na base.")


# ==== 2. Verificar Progresso no Backup ====

processed_data = []
if BACKUP_PATH.exists():
    with open(BACKUP_PATH, "r", encoding="utf-8") as f:
        for line in f:
            processed_data.append(json.loads(line))
    print(f"🔄 Retomando de backup: {len(processed_data)} embeddings já estão salvos!")
else:
    print("🆕 Nenhum backup encontrado. Iniciando do zero.")

# Separa apenas os chunks que ainda não foram processados
chunks_to_process = chunks[len(processed_data):]


# ==== 3. Gerar embeddings (Apenas do que falta) ====

if len(chunks_to_process) > 0:
    print("🔹 Inicializando cliente Gemini...")
    client = genai.Client(api_key=GOOGLE_GENAI_API_KEY)
    
    print(f"🔹 Gerando embeddings para os {len(chunks_to_process)} chunks restantes...")
    
    # Abre o arquivo de backup em modo 'append' (adiciona no final sem apagar o que já tem)
    with open(BACKUP_PATH, "a", encoding="utf-8") as f_out:
        
        texts = [c["chunk_text"] for c in chunks_to_process]
        
        # Processando em lotes de 20
        for i in tqdm(range(0, len(texts), 20)):
            text_batch = texts[i:i+20]
            chunk_batch = chunks_to_process[i:i+20]
            
            try:
                response = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=text_batch,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        title="Base de Conhecimento Tide Menopausa"
                    )
                )

                # Salva cada resultado imediatamente no arquivo de backup e na memória
                for chunk, emb in zip(chunk_batch, response.embeddings):
                    vec = normalize(emb.values)
                    record = {"chunk": chunk, "vector": vec}
                    
                    # Salva no disco
                    f_out.write(json.dumps(record) + "\n")
                    # Mantém na memória para o passo do Qdrant
                    processed_data.append(record)
                    
                time.sleep(15) # Pausa de segurança da API
                
            except Exception as e:
                print("\n❌ Erro ou limite da API atingido. O seu progresso está salvo até o lote atual.")
                print(f"Detalhe do erro: {e}")
                print("Pare o script e tente rodar novamente amanhã para continuar de onde parou.")
                exit() # Interrompe a execução com segurança
                
else:
    print("✅ Todos os embeddings já foram gerados e estão prontos no backup local!")


# ==== 4. Conectar e Enviar para o Qdrant ====
# Só chega aqui se não tiver dado erro na API de embeddings

print("🔹 Conectando ao Qdrant Cloud...")
qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


print(f"🔹 Recriando coleção '{COLLECTION_NAME}' com {EMBED_DIM} dimensões...")
qdrant.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=models.VectorParams(
        size=EMBED_DIM, 
        distance=models.Distance.COSINE
    )
)

print("🔹 Inserindo pontos finais no Qdrant...")
BATCH_SIZE = 64
buffer_points = []

for i, data in enumerate(tqdm(processed_data)):
    chunk = data["chunk"]
    emb = data["vector"]
    
    fonte = chunk.get("source") or chunk.get("metadata", {}).get("source")

    payload = {
        "id_original": chunk.get("original_id"),
        "indice_de_blocos": chunk.get("chunk_index"),
        "texto": chunk.get("chunk_text"),
        "fonte": fonte,
    }

    buffer_points.append(
        models.PointStruct(id=i, vector=emb, payload=payload)
    )

    if len(buffer_points) >= BATCH_SIZE:
        qdrant.upsert(collection_name=COLLECTION_NAME, points=buffer_points)
        buffer_points = []

if buffer_points:
    qdrant.upsert(collection_name=COLLECTION_NAME, points=buffer_points)

print("🎉 Sucesso absoluto! A base de dados da Tide está online e vetorizada no Qdrant.")

