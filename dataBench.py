import pandas as pd
from datasets import load_dataset

# Load all QA pairs
all_qa = load_dataset("cardiffnlp/databench", name="qa", split="train")

# Load SemEval 2025 task 8 Question-Answer splits
semeval_train_qa = load_dataset("cardiffnlp/databench", name="semeval", split="train")
semeval_dev_qa = load_dataset("cardiffnlp/databench", name="semeval", split="dev")
semeval_test_qa = load_dataset("cardiffnlp/databench", name="semeval", split="test")

# "001_Forbes", the id of the dataset
ds_id = all_qa['dataset'][0] 

# full dataset
df = pd.read_parquet(f"hf://datasets/cardiffnlp/databench/data/{ds_id}/all.parquet")

# sample dataset
df = pd.read_parquet(f"hf://datasets/cardiffnlp/databench/data/{ds_id}/sample.parquet")
