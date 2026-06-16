import evaluate
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer, BertForSequenceClassification, Trainer, TrainingArguments,
    EarlyStoppingCallback
)
from models import BertForSequenceClassificationWithResidual

# 加载 SST-2 数据集
dataset = load_dataset("glue", "sst2")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def tokenize_function(examples):
    return tokenizer(examples["sentence"], padding="max_length", truncation=True, max_length=128)

tokenized_datasets = dataset.map(tokenize_function, batched=True)
train_dataset = tokenized_datasets["train"]
eval_dataset = tokenized_datasets["validation"]

accuracy = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return accuracy.compute(predictions=predictions, references=labels)

# 修改点：evaluation_strategy → eval_strategy，并增加 save_total_limit
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",              # 原 evaluation_strategy
    save_strategy="epoch",
    save_total_limit=2,                 # 只保留最近2个检查点，节省空间
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=5,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    logging_dir="./logs",
    logging_steps=10,
    report_to="none",
)

def train_and_evaluate(model_class, model_name):
    if model_class == "original":
        model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
    else:
        model = BertForSequenceClassificationWithResidual.from_pretrained("bert-base-uncased", num_labels=2)
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    eval_result = trainer.evaluate()
    return eval_result["eval_accuracy"]

if __name__ == "__main__":
    print("训练原始 BERT...")
    acc_orig = train_and_evaluate("original", "bert-base-uncased")
    print(f"原始 BERT 准确率: {acc_orig:.4f}")
    
    print("训练改进 BERT...")
    acc_improved = train_and_evaluate("improved", "bert-with-residual")
    print(f"改进 BERT 准确率: {acc_improved:.4f}")
    
    print(f"提升: +{(acc_improved - acc_orig)*100:.2f}%")