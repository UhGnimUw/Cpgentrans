"""
向量数据库加载脚本 - Chinese Poetry数据集
"""
import json
import os
import requests
from pathlib import Path
from tqdm import tqdm
import yaml

SCRIPT_DIR = Path(__file__).parent

config_path = SCRIPT_DIR.parent / "config" / "config.yaml"
with open(config_path, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

DATA_DIR = SCRIPT_DIR.parent / "chinese-poetry"
CHROMA_DIR = SCRIPT_DIR.parent / "chroma_db"
PROGRESS_FILE = SCRIPT_DIR / "vectorize_progress.json"
COLLECTION_NAME = config.get('LOAD_POETRY_COLLECTION_NAME', 'poetry')
EMBEDDING_API_URL = config.get('EMBEDDING_BASE_URL', 'http://localhost:8988')
EMBEDDING_MODEL = config.get('EMBEDDING_MODEL', 'bge-m3')
BATCH_SIZE = config.get('LOAD_POETRY_BATCH_SIZE', 128)


def load_progress():
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"last_index": 0, "total": 0}


def save_progress(progress):
    with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
        json.dump(progress, f, ensure_ascii=False)


def get_embedding(texts):
    try:
        response = requests.post(f"{EMBEDDING_API_URL}/embeddings", json={"model": EMBEDDING_MODEL, "input": texts}, timeout=120)
        response.raise_for_status()
        result = response.json()
        return [item['embedding'] for item in result['data']]
    except Exception as e:
        print(f"Embedding API调用失败: {e}")
        return None


def init_chroma():
    import chromadb
    print(f"初始化ChromaDB: {CHROMA_DIR}")
    os.makedirs(CHROMA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"已删除旧collection: {COLLECTION_NAME}")
    except:
        pass
    collection = client.create_collection(name=COLLECTION_NAME, metadata={"description": "Chinese Poetry RAG Database"})
    print(f"创建新collection: {COLLECTION_NAME}")
    return collection


def load_json_data(file_path):
    print(f"加载数据: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"共 {len(data)} 条")
    return data


def load_all_documents():
    all_docs = []
    train_file = DATA_DIR / "train.json"
    test_file = DATA_DIR / "test.json"

    if train_file.exists():
        train_data = load_json_data(train_file)
        for idx, item in enumerate(train_data):
            text = item.get('text1', '')
            if text:
                all_docs.append({"id": f"train_{idx}", "text": text, "source": "train"})

    if test_file.exists():
        test_data = load_json_data(test_file)
        for idx, item in enumerate(test_data):
            text = item.get('text1', '')
            if text:
                all_docs.append({"id": f"test_{idx}", "text": text, "source": "test"})

    return all_docs


def vectorize_and_store(collection, documents, resume=True):
    progress = load_progress() if resume else {"last_index": 0, "total": len(documents)}
    start_index = progress["last_index"] if resume else 0
    total = len(documents)

    if start_index >= total:
        print("所有文档已处理完成")
        return

    print(f"从第 {start_index} 条开始，继续剩余 {total - start_index} 条")

    with tqdm(total=total, initial=start_index, desc="向量化进度", unit="条") as pbar:
        for i in range(start_index, total, BATCH_SIZE):
            batch = documents[i:i + BATCH_SIZE]
            texts = [doc["text"] for doc in batch]
            embeddings = get_embedding(texts)
            if embeddings is None:
                print(f"批次 {i}-{i+len(batch)} embedding失败，跳过")
                continue

            ids = [doc["id"] for doc in batch]
            metadatas = [{"source": doc["source"]} for doc in batch]

            try:
                collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
            except Exception as e:
                print(f"批次插入失败: {e}")
                continue

            progress["last_index"] = i + len(batch)
            progress["total"] = total
            pbar.update(len(batch))
            save_progress(progress)

            if (i // BATCH_SIZE + 1) % 5 == 0:
                print(f"\n已处理 {progress['last_index']}/{total} 条")

    print(f"\n向量化完成！共处理 {progress['last_index']} 条")


def main():
    print("=" * 60)
    print("Chinese Poetry 向量化工具")
    print("=" * 60)

    print("\n[步骤1] 检查Embedding API...")
    try:
        response = requests.get(f"{EMBEDDING_API_URL}/health", timeout=5)
        if response.status_code == 200:
            print(f"✓ Embedding API 正常: {EMBEDDING_API_URL}")
        else:
            print(f"✗ Embedding API 异常: {response.status_code}")
    except Exception as e:
        print(f"✗ 无法连接Embedding API: {e}")
        print(f"  请确保 embedding_server.py 已启动在 {EMBEDDING_API_URL}")
        return

    print("\n[步骤2] 初始化ChromaDB...")
    collection = init_chroma()

    print("\n[步骤3] 加载数据文件...")
    all_documents = load_all_documents()
    print(f"共加载 {len(all_documents)} 条文档")

    print("\n[步骤4] 向量化并写入ChromaDB...")
    vectorize_and_store(collection, all_documents, resume=True)

    print("\n[步骤5] 验证结果...")
    count = collection.count()
    print(f"Collection '{COLLECTION_NAME}' 共有 {count} 条文档")

    print("\n" + "=" * 60)
    print("向量化完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
