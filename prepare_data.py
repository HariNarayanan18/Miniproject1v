import pandas as pd 
from datasets import Dataset 
from transformers import AutoTokenizer 
# Load cleaned datasets 
train_df = pd.read_csv("train_clean.csv") 
test_df = pd.read_csv("test_clean.csv") 
# Map text labels to numbers (model needs numbers)
label_map = {"toxic": 0, "non-toxic": 1}
train_df['label'] = train_df['label'].map(label_map)
test_df['label'] = test_df['label'].map(label_map)
# Convert to Hugging Face datasets
train_ds = Dataset.from_pandas(train_df)
test_ds = Dataset.from_pandas(test_df)
# Load mBERT tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
# Tokenization function
def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)
# Apply tokenization
train_ds = train_ds.map(tokenize, batched=True, batch_size=32)
test_ds = test_ds.map(tokenize, batched=True, batch_size=32)
# Save tokenized datasets to disk
train_ds.save_to_disk("train_tokenized")
test_ds.save_to_disk("test_tokenized")
print("✅ Tokenization complete. Saved tokenized datasets.")