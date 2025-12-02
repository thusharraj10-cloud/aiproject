import os
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
import sacrebleu

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "challenge1"
MODEL_DIR = BASE_DIR / "models" / "decoder_only_nl"
RESULTS_DIR = BASE_DIR / "results"

# Small decoder-only multilingual model with Dutch support
MODEL_NAME = "bigscience/bloom-560m"


def load_tsv(path: Path):
    df = pd.read_csv(path, sep="\t")
    df = df.dropna(subset=["src", "tgt"])
    return Dataset.from_pandas(df)





def preprocess_function(examples, tokenizer, max_length=256):
    inputs = [f"Translate English to Dutch: {s}" for s in examples["src"]]
    targets = examples["tgt"]

    model_inputs = tokenizer(
        inputs,
        max_length=max_length,
        truncation=True,
        padding=False,  # no manual padding
    )

    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets,
            max_length=max_length,
            truncation=True,
            padding=False,  # no manual padding
        )

    input_ids = []
    labels_ids = []

    for input_seq, label_seq in zip(model_inputs["input_ids"], labels["input_ids"]):
        concatenated = input_seq + label_seq + [tokenizer.eos_token_id]
        input_ids.append(concatenated)

        labels_concatenated = [-100] * len(input_seq) + label_seq + [tokenizer.eos_token_id]
        labels_ids.append(labels_concatenated)

    return {
        "input_ids": input_ids,
        "labels": labels_ids,
    }



def compute_bleu(preds, refs):
    bleu = sacrebleu.corpus_bleu(preds, [refs])
    return bleu.score


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    if torch.cuda.is_available():
        model.to("cuda")

    train_path = DATA_DIR / "train_software_en_nl.tsv"
    dev_path = DATA_DIR / "dev_software_en_nl.tsv"
    test_sw_path = DATA_DIR / "test_software_en_nl.tsv"

    train_dataset = load_tsv(train_path)
    dev_dataset = load_tsv(dev_path)
    test_sw_dataset = load_tsv(test_sw_path)

    def tokenize_fn(examples):
        return preprocess_function(examples, tokenizer)

    tokenized_train = train_dataset.map(tokenize_fn, batched=True, remove_columns=train_dataset.column_names)
    tokenized_dev = dev_dataset.map(tokenize_fn, batched=True, remove_columns=dev_dataset.column_names)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    training_args = TrainingArguments(
        output_dir=str(MODEL_DIR),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=5e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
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
        eval_dataset=tokenized_dev,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(str(MODEL_DIR))

    # Evaluation on software domain test set
    preds = []
    for text in test_sw_dataset["src"]:
        input_text = f"Translate English to Dutch: {text}"
        inputs = tokenizer(input_text, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        outputs = model.generate(**inputs, max_length=256)
        pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Remove prompt from generated text
        pred = pred.replace(input_text, "").strip()
        preds.append(pred)

    refs = test_sw_dataset["tgt"]
    test_bleu = compute_bleu(preds, refs)

    metrics_file = RESULTS_DIR / "ch1_decoder_only_metrics.txt"
    with open(metrics_file, "w", encoding="utf-8") as f:
        f.write(f"Software test BLEU: {test_bleu:.2f}\n")

    print(f"Software test BLEU: {test_bleu:.2f}")
    print(f"Metrics saved to: {metrics_file}")


if __name__ == "__main__":
    main()
