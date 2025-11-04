import torch 
from transformers import BertForSequenceClassification, Trainer, TrainingArguments
from datasets import load_from_disk 
# 1. Load tokenized datasets
train_dataset = load_from_disk("train_tokenized") 
test_dataset = load_from_disk("test_tokenized") 

# 2. Load mBERT model (binary classification)
model = BertForSequenceClassification.from_pretrained(
    "bert-base-multilingual-cased",
    num_labels=2
)

# 3. Training arguments (minimal for old versions)
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=16,  # Faster
    per_device_eval_batch_size=16,
    num_train_epochs=1,  # Quick review version
    learning_rate=2e-5
)

# 4. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

# 5. Train the model
trainer.train()

# 6. Save trained model
model.save_pretrained("toxic_comment_model")
print("✅ Model training complete. Saved in toxic_comment_model folder.")