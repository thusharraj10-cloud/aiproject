from pathlib import Path

import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "challenge2"
MODEL_DIR = BASE_DIR / "models" / "qe_model_es"
RESULTS_DIR = BASE_DIR / "results"

MODEL_NAME = "xlm-roberta-base"  # multilingual model (supports English & Spanish)


def load_tsv(path: Path):
    df = pd.read_csv(path, sep="\t")
    df = df.dropna(subset=["src", "mt", "label"])
    return Dataset.from_pandas(df)


def preprocess_function(examples, tokenizer, max_length=256):
    # Input: English source + MT output in Spanish
    texts = [
        f"Source: {s}\nMT: {m}"
        for s, m in zip(examples["src"], examples["mt"])
    ]
    encodings = tokenizer(
        texts,
        max_length=max_length,
        truncation=True,
        padding="max_length",
    )
    encodings["labels"] = examples["label"]
    return encodings


def compute_metrics(pred):
    logits, labels = pred
    preds = logits.argmax(axis=-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    return {"accuracy": acc, "f1": f1}


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    )

    if torch.cuda.is_available():
        model.to("cuda")

    train_path = DATA_DIR / "train_qe.tsv"
    test_path = DATA_DIR / "test_qe.tsv"

    train_ds = load_tsv(train_path)
    test_ds = load_tsv(test_path)

    def token_fn(batch):
        return preprocess_function(batch, tokenizer)

    tokenized_train = train_ds.map(token_fn, batched=True)
    tokenized_test = test_ds.map(token_fn, batched=True)

    training_args = TrainingArguments(
        output_dir=str(MODEL_DIR),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    metrics = trainer.evaluate(tokenized_test)
    print(metrics)

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    metrics_file = RESULTS_DIR / "ch2_qe_metrics.txt"
    with open(metrics_file, "w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")

    print(f"Metrics saved to: {metrics_file}")


if __name__ == "__main__":
    main()
