import os
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    MarianMTModel,
    MarianTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
import sacrebleu


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "challenge1"
MODEL_DIR = BASE_DIR / "models" / "encoder_decoder_nl"
RESULTS_DIR = BASE_DIR / "results"

# Choose a small English->Dutch Marian model
MODEL_NAME = "Helsinki-NLP/opus-mt-en-nl"


def load_tsv(path: Path):
    df = pd.read_csv(path, sep="\t")
    # Expect columns "src" and "tgt"
    df = df.dropna(subset=["src", "tgt"])
    return Dataset.from_pandas(df)


def preprocess_function(examples, tokenizer, max_source_length=128, max_target_length=128):
    inputs = examples["src"]
    targets = examples["tgt"]

    model_inputs = tokenizer(
        inputs,
        max_length=max_source_length,
        truncation=True,
    )

    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets,
            max_length=max_target_length,
            truncation=True,
        )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def compute_bleu(preds, refs):
    # preds: list of strings
    # refs: list of strings
    bleu = sacrebleu.corpus_bleu(preds, [refs])
    return bleu.score


def main():
    # Create dirs
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load model & tokenizer
    tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
    model = MarianMTModel.from_pretrained(MODEL_NAME)

    # Use GPU if available
    if torch.cuda.is_available():
        model.to("cuda")

    # Load datasets
    train_path = DATA_DIR / "train_software_en_nl.tsv"
    dev_path = DATA_DIR / "dev_software_en_nl.tsv"
    test_sw_path = DATA_DIR / "test_software_en_nl.tsv"

    train_dataset = load_tsv(train_path)
    dev_dataset = load_tsv(dev_path)
    test_sw_dataset = load_tsv(test_sw_path)

    # Tokenize datasets
    def tokenization_fn(examples):
        return preprocess_function(examples, tokenizer)

    tokenized_train = train_dataset.map(tokenization_fn, batched=True)
    tokenized_dev = dev_dataset.map(tokenization_fn, batched=True)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(MODEL_DIR),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=5e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        weight_decay=0.01,
        save_total_limit=2,
        num_train_epochs=3,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
    )

    # Define a simple compute_metrics function for dev set
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        # Decode predictions
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

        # Replace -100 in the labels (ignored index) with tokenizer.pad_token_id
        labels = [[(l if l != -100 else tokenizer.pad_token_id) for l in label] for label in labels]
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        bleu = compute_bleu(decoded_preds, decoded_labels)

        return {"bleu": bleu}

    # Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_dev,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Train
    trainer.train()

    # Save final model
    trainer.save_model(str(MODEL_DIR))

    # Evaluate on software test set
    # Use generate() to produce translations
    test_src = test_sw_dataset["src"]
    preds = []
    for text in test_src:
        batch = tokenizer.prepare_seq2seq_batch([text], return_tensors="pt")
        if torch.cuda.is_available():
            batch = {k: v.to("cuda") for k, v in batch.items()}
        with torch.no_grad():
            generated = model.generate(**batch, max_length=128)
        pred = tokenizer.decode(generated[0], skip_special_tokens=True)
        preds.append(pred)

    refs = test_sw_dataset["tgt"]
    test_bleu = compute_bleu(preds, refs)

    # Save metrics
    metrics_file = RESULTS_DIR / "ch1_encoder_decoder_metrics.txt"
    with open(metrics_file, "w", encoding="utf-8") as f:
        f.write(f"Software test BLEU: {test_bleu:.2f}\n")

    print(f"Software test BLEU: {test_bleu:.2f}")
    print(f"Metrics saved to: {metrics_file}")


if __name__ == "__main__":
    main()
