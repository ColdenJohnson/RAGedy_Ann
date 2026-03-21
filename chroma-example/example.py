import os
from dotenv import load_dotenv
import chromadb

load_dotenv()

client = chromadb.CloudClient(
    api_key=os.getenv("CHROMA_API_KEY"),
    tenant=os.getenv("CHROMA_TENANT"),
    database=os.getenv("CHROMA_DATABASE"),
)

collection = client.get_or_create_collection("books")

documents = [
    "Dune is a science fiction novel set on the desert planet Arrakis, following Paul Atreides.",
    "The Hitchhiker's Guide to the Galaxy is a comedic science fiction series by Douglas Adams.",
    "Neuromancer is a cyberpunk novel by William Gibson about a washed-up hacker hired for a heist.",
    "Foundation by Isaac Asimov follows mathematician Hari Seldon's plan to preserve civilization.",
    "Ender's Game by Orson Scott Card follows a child prodigy trained in battle simulations to fight aliens.",
]
ids = ["dune", "hitchhiker", "neuromancer", "foundation", "enders-game"]
metadatas = [
    {"author": "Frank Herbert", "year": 1965},
    {"author": "Douglas Adams", "year": 1979},
    {"author": "William Gibson", "year": 1984},
    {"author": "Isaac Asimov", "year": 1951},
    {"author": "Orson Scott Card", "year": 1985},
]

print("=== Ingesting Documents ===")
for doc_id, doc, meta in zip(ids, documents, metadatas):
    print(f"  [{doc_id}] ({meta['author']}, {meta['year']}) {doc[:60]}...")

collection.upsert(documents=documents, ids=ids, metadatas=metadatas)
print(f"\nTotal documents in collection: {collection.count()}\n")

query = "space exploration and survival on alien worlds"
print(f"=== Query ===\n  \"{query}\"\n")

results = collection.query(query_texts=[query], n_results=3)

print("=== Results ===")
for i, (doc_id, doc, meta, dist) in enumerate(zip(
    results["ids"][0],
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0],
), start=1):
    print(f"  {i}. [{doc_id}] distance={dist:.4f}")
    print(f"     {meta['author']} ({meta['year']})")
    print(f"     {doc}")
    print()
