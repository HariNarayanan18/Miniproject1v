import pandas as pd

# Load your Tamil/Thanglish dataset
df = pd.read_csv("tamil_toxic_dataset.csv")

# Show all samples
print(df)

# How many toxic vs non-toxic?
print("\nClass distribution:")
print(df['label'].value_counts())

