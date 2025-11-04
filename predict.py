import torch
from transformers import BertTokenizer, BertForSequenceClassification, pipeline

# 1. Load trained model + tokenizer
model_path = "toxic_comment_model"   # folder where train_module.py saved the model
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)

# 2. Select device (GPU if available, else CPU)
device = 0 if torch.cuda.is_available() else -1

# 3. Create pipeline
classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    device=device,
    return_all_scores=False
)

print("\n=== TOXICITY DETECTOR (Custom mBERT Model) ===")
print("Type a sentence to check if it’s toxic or non-toxic.")
print("Type 'exit' or 'quit' to stop.\n" + "-"*50)

# 4. Interactive loop
while True:
    text = input("Enter comment: ").strip()
    if text.lower() in ("exit", "quit"):
        print("Goodbye 👋")
        break
    if not text:
        continue

    res = classifier(text)[0]
    label = res["label"]
    score = res["score"]

    print(f"Prediction: {label} | Confidence: {score:.4f}")
    print("-" * 50)
