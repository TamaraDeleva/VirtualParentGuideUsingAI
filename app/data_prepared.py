import pandas as pd
import faiss

final_dataset = pd.read_pickle(
    "../data/dataset_embeddings.pkl"
)

index = faiss.read_index(
    "../data/milestones.index"
)

# final_dataset = pd.read_pickle(
#     "../data/dataset_embeddings_arctic_embed.pkl"
# )
#
# index = faiss.read_index(
#     "../data/milestones_arctic_embed.index"
# )
#
# final_dataset = pd.read_pickle(
#     "../data/dataset_embeddings_bge_m3.pkl"
# )
#
# index = faiss.read_index(
#     "../data/milestones_bge_m3.index"
# )
#
# final_dataset = pd.read_pickle(
#     "../data/dataset_embeddings_mxbai.pkl"
# )
#
# index = faiss.read_index(
#     "../data/milestones_mxbai.index"
# )