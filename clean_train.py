import pandas as pd

# Load the train file
df_train = pd.read_csv("C:\\PSGTECH\\Sem-3\\Mini Project\\test\\dataset\\eng_tam_train_prepro_nonaug1.csv")

# Map numeric labels to toxic / non-toxic
label_map = {0: "toxic", 1: "non-toxic", 2: "toxic"}
df_train['label'] = df_train['label'].map(label_map)

# Remove duplicates
df_train.drop_duplicates(subset=["text", "label"], inplace=True)

# Drop empty or null texts
df_train['text'] = df_train['text'].astype(str).str.strip()
df_train = df_train[df_train['text'] != ""]
df_train.dropna(subset=["text"], inplace=True)

# Save cleaned version
df_train.to_csv("train_clean.csv", index=False)
print(f"Cleaned training dataset saved as train_clean.csv with {len(df_train)} rows")
