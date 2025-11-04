import pandas as pd

# Load the test file
df_test = pd.read_csv("C:\\PSGTECH\\Sem-3\\Mini Project\\test\\dataset\\eng_tam_test_prepro_nonaug1.csv")

# Map numeric labels to toxic / non-toxic
label_map = {0: "toxic", 1: "non-toxic", 2: "toxic"}
df_test['label'] = df_test['label'].map(label_map)

# Remove duplicates
df_test.drop_duplicates(subset=["text", "label"], inplace=True)

# Drop empty or null texts
df_test['text'] = df_test['text'].astype(str).str.strip()
df_test = df_test[df_test['text'] != ""]
df_test.dropna(subset=["text"], inplace=True)

# Save cleaned version
df_test.to_csv("test_clean.csv", index=False)
print(f"Cleaned test dataset saved as test_clean.csv with {len(df_test)} rows")
