import pandas as pd
import numpy as np
import ollama
import faiss

all_periods = pd.read_excel(
    "../data/general_dataset.xlsx",
    sheet_name=None
)

frames = []

for age_period, dataset in all_periods.items():
    dataset["age_period"] = age_period
    frames.append(dataset)

final_dataset = pd.concat(
    frames,
    ignore_index=True
)

columns = [
    "warning sign",
    "advice"
]

final_dataset[columns] = final_dataset[columns].fillna("")

final_dataset["embedding_text"] = (
    "ID: " + final_dataset["ID"].astype(str) + ". " +
    "Age min: " + final_dataset["age min (months)"].astype(str) + ". " +
    "Age max: " + final_dataset["age max (months)"].astype(str) + ". " +
    "Gender: " + final_dataset["gender"].astype(str) + ". " +
    "Category: " + final_dataset["category"].astype(str) + ". " +
    "Milestone: " + final_dataset["milestone"].astype(str) + ". " +
    "Type: " + final_dataset["type of milestone"].astype(str) + ". " +
    "Warning sign: " + final_dataset["warning sign"].astype(str) + ". " +
    "Advice: " + final_dataset["advice"].astype(str)
)

embeddings = []


for text in final_dataset["embedding_text"]:
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )
    # response = ollama.embeddings(
    #     model="snowflake-arctic-embed",
    #     prompt=text
    # )
    # response = ollama.embeddings(
    #     model="bge-m3",
    #     prompt=text
    # )
    # response = ollama.embeddings(
    #     model="mxbai-embed-large",
    #     prompt=text
    # )
    embeddings.append(response["embedding"])

final_dataset["embedding"] = embeddings
vectors = np.array(embeddings).astype("float32")
index = faiss.IndexFlatL2(vectors.shape[1])
index.add(vectors)

final_dataset.to_pickle("../data/dataset_embeddings.pkl")
# final_dataset.to_pickle("../data/dataset_embeddings_arctic_embed.pkl")
# final_dataset.to_pickle("../data/dataset_embeddings_bge_m3.pkl")
# final_dataset.to_pickle("../data/dataset_embeddings_mxbai.pkl")

faiss.write_index(
    index,
    "../data/milestones.index"
)

# faiss.write_index(
#     index,
#     "../data/dataset_embeddings_arctic_embed.pkl"
# )

# faiss.write_index(
#     index,
#     "../data/dataset_embeddings_bge_m3.pkl"
# )

# faiss.write_index(
#     index,
#     "../data/dataset_embeddings_mxbai.pkl"
# )