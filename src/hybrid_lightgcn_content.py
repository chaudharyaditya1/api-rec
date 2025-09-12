import os
import pandas as pd
import numpy as np
from collections import defaultdict

# Optional: For TF-IDF and BERT
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA

try:
    from sentence_transformers import SentenceTransformer
    BERT_AVAILABLE = True
except ImportError:
    BERT_AVAILABLE = False

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data_final')

def load_all_data():
    files = [
        'api_popularity.csv', 'api_similarity.csv', 'apis.csv', 'mashups.csv',
        'recs_tailboost_top10.csv', 'test_edges.csv', 'train_edges.csv', 'val_edges.csv'
    ]
    dfs = {}
    for fname in files:
        path = os.path.join(DATA_DIR, fname)
        dfs[fname.replace('.csv', '')] = pd.read_csv(path)
    return dfs

def build_interaction_matrix(train_edges, num_mashups, num_apis):
    # Build a sparse matrix (mashup_id, api_id) -> 1
    interaction = np.zeros((num_mashups, num_apis), dtype=np.float32)
    for row in train_edges.itertuples(index=False):
        if row.mashup_id < num_mashups and row.api_id < num_apis:
            interaction[row.mashup_id, row.api_id] = 1.0
    return interaction

def compute_tfidf_embeddings(apis):
    apis['text'] = apis['api_name'].astype(str) + ' ' + apis['api_category'].astype(str)
    vectorizer = TfidfVectorizer(max_features=256)
    tfidf_matrix = vectorizer.fit_transform(apis['text'])
    return tfidf_matrix.toarray()

def compute_bert_embeddings(apis):
    if not BERT_AVAILABLE:
        print("sentence-transformers not installed, skipping BERT embeddings.")
        return None
    apis['text'] = apis['api_name'].astype(str) + ' ' + apis['api_category'].astype(str)
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return model.encode(apis['text'].tolist(), show_progress_bar=True)

def reduce_dimensionality(embeddings, dim=64):
    pca = PCA(n_components=dim)
    return pca.fit_transform(embeddings)

def get_cold_warm_api_ids(api_popularity):
    cold_api_ids = api_popularity[api_popularity['pop_bin'] == 'tail']['api_id'].astype(int).tolist()
    warm_api_ids = api_popularity[api_popularity['pop_bin'] == 'head']['api_id'].astype(int).tolist()
    return cold_api_ids, warm_api_ids

def stub_train_lightgcn(interaction_matrix):
    # This is a stub. Replace with your LightGCN training code.
    # For demonstration, we use random embeddings.
    num_apis = interaction_matrix.shape[1]
    emb_dim = 64
    print("Stub: Training LightGCN (replace with actual implementation)")
    np.random.seed(42)
    return np.random.randn(num_apis, emb_dim).astype(np.float32)

def build_hybrid_embeddings(lightgcn_emb, content_emb, apis, cold_api_ids):
    hybrid_emb = np.zeros_like(lightgcn_emb)
    api_id_to_idx = {api_id: idx for idx, api_id in enumerate(apis['api_id'])}
    for idx, api_id in enumerate(apis['api_id']):
        if api_id in cold_api_ids:
            hybrid_emb[idx] = content_emb[idx]
        else:
            hybrid_emb[idx] = lightgcn_emb[idx]
    return hybrid_emb

def main():
    print("Loading all data files...")
    dfs = load_all_data()
    api_popularity = dfs['api_popularity']
    api_similarity = dfs['api_similarity']
    apis = dfs['apis']
    mashups = dfs['mashups']
    recs_tailboost_top10 = dfs['recs_tailboost_top10']
    test_edges = dfs['test_edges']
    train_edges = dfs['train_edges']
    val_edges = dfs['val_edges']

    print("Preparing interaction matrix...")
    num_mashups = max(train_edges['mashup_id'].max(), mashups['mashup_id'].max()) + 1
    num_apis = max(train_edges['api_id'].max(), apis['api_id'].max()) + 1
    interaction_matrix = build_interaction_matrix(train_edges, num_mashups, num_apis)

    print("Computing TF-IDF embeddings for APIs...")
    tfidf_emb = compute_tfidf_embeddings(apis)
    tfidf_emb_reduced = reduce_dimensionality(tfidf_emb, dim=64)

    if BERT_AVAILABLE:
        print("Computing BERT embeddings for APIs...")
        bert_emb = compute_bert_embeddings(apis)
        bert_emb_reduced = reduce_dimensionality(bert_emb, dim=64)
    else:
        bert_emb_reduced = None

    print("Identifying cold-start and warm APIs...")
    cold_api_ids, warm_api_ids = get_cold_warm_api_ids(api_popularity)

    print("Training LightGCN (stub)...")
    lightgcn_api_emb = stub_train_lightgcn(interaction_matrix)

    print("Building hybrid embeddings (using TF-IDF for cold-start)...")
    hybrid_emb = build_hybrid_embeddings(lightgcn_api_emb, tfidf_emb_reduced, apis, cold_api_ids)

    print("Hybrid embeddings shape:", hybrid_emb.shape)
    print("Ready for recommendation and evaluation!")

    # Example: Recommend top-10 APIs for a mashup (user) using cosine similarity
    from sklearn.metrics.pairwise import cosine_similarity
    mashup_id = 0  # Example mashup
    # For demonstration, use a random mashup embedding (replace with LightGCN user embedding)
    user_emb = np.random.randn(1, hybrid_emb.shape[1])
    scores = cosine_similarity(user_emb, hybrid_emb).flatten()
    top_k = np.argsort(scores)[::-1][:10]
    recommended_api_ids = apis.iloc[top_k]['api_id'].tolist()
    print(f"Top-10 recommended APIs for mashup {mashup_id}:", recommended_api_ids)

    # You can now proceed to evaluate using test_edges, recs_tailboost_top10, etc.

if __name__ == '__main__':
    main()