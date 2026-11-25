#!/usr/bin/env python3

"""
Train ModernBERT-base model for abstract classification.
"""

import argparse
import json
import random
import shutil
from pathlib import Path
import os

import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from datasets import Dataset

# 1. Configuration
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.environ.get("MMBERT_BASE_MODEL_ID", "jhu-clsp/mmBERT-base"),
    )
    parser.add_argument(
        "--input-file",
        default=(
            "data/annotated/02_sample_selection/"
            "training_data_annotated_qwen.parquet"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/models/mmbert-trained-invalid-abstracts-class"),
    )
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


ARGS = parse_args()
random.seed(ARGS.seed)
np.random.seed(ARGS.seed)
torch.manual_seed(ARGS.seed)
torch.cuda.manual_seed_all(ARGS.seed)

MODEL_NAME = ARGS.model
OUTPUT_DIR = ARGS.output_dir
FINAL_DIR = OUTPUT_DIR / "final"
CHECKPOINT_DIR = OUTPUT_DIR / ".training-checkpoints"
STAGING_DIR = OUTPUT_DIR / ".final-export"
MAX_LENGTH = ARGS.max_length
BATCH_SIZE = ARGS.batch_size
GRAD_ACCUM_STEPS = ARGS.gradient_accumulation_steps
EPOCHS = ARGS.epochs
LEARNING_RATE = ARGS.learning_rate

# ---------------------------------------------------------
# 2. Data Preparation & Stratified Split
# ---------------------------------------------------------

# prepare annotated data
df = pd.read_parquet(ARGS.input_file, engine="pyarrow")
missing_abstracts = df["abstract"].isna()
if missing_abstracts.any():
    raise ValueError(
        f"Found {int(missing_abstracts.sum())} records with missing abstracts"
    )

df['label'] = pd.to_numeric(df['label'], errors='coerce')
invalid_labels = ~df['label'].isin([0, 1])
if invalid_labels.any():
    invalid_values = sorted(
        df.loc[invalid_labels, 'label']
        .drop_duplicates()
        .astype("string")
        .fillna("NaN")
    )
    raise ValueError(
        f"Expected every label to be 0 or 1, but found "
        f"{int(invalid_labels.sum())} invalid labels: {invalid_values}"
    )

df['abstract'] = df['abstract'].astype(str)
print(f"Number of training records with binary labels: {len(df)}")

# We use StratifiedShuffleSplit to maintain the positive ratio in both sets
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=ARGS.seed)

# Get indices for split
train_idxs, val_idxs = next(splitter.split(df, df["label"]))

train_df = df.iloc[train_idxs].reset_index(drop=True)
val_df = df.iloc[val_idxs].reset_index(drop=True)

print(f"Train documents: {len(train_df)}")
print(f"Validation documents: {len(val_df)}")
print(f"Positive ratio in val: {val_df['label'].mean():.2%}")

# Convert to Hugging Face Datasets
# We rename label to labels here for convenience
train_dataset = Dataset.from_pandas(train_df).rename_column("label", "labels")
val_dataset = Dataset.from_pandas(val_df).rename_column("label", "labels")

# ---------------------------------------------------------
# 3. Tokenization
# ---------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def preprocess_function(examples):
    return tokenizer(
        examples["abstract"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False
    )


cols_to_remove = [c for c in train_dataset.column_names if c != "labels"]
encoded_train = train_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=cols_to_remove
)
encoded_val = val_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=cols_to_remove
)

print(f"Train documents (after encoding): {len(encoded_train)}")
print(f"Validation documents (after encoding): {len(encoded_val)}")


# ---------------------------------------------------------
# 4. Custom Trainer for Class Imbalance
# ---------------------------------------------------------

class WeightedLossTrainer(Trainer):
    def __init__(self, *args, pos_weight=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weight = pos_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )
        logits = outputs.get("logits")

        # Weighted CrossEntropyLoss: weight[1] upweights the positive class
        pw = self.pos_weight if self.pos_weight is not None else 1.0
        weight = torch.tensor([1.0, pw], device=labels.device, dtype=torch.float)
        loss_fct = torch.nn.CrossEntropyLoss(weight=weight)
        loss = loss_fct(logits, labels.long())

        return (loss, outputs) if return_outputs else loss


# ---------------------------------------------------------
# 5. Metrics & Model Setup
# ---------------------------------------------------------

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='binary', pos_label=0, zero_division=0
    )
    acc = accuracy_score(labels, predictions)

    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


# ---------------------------------------------------------
# 6. Training Execution
# ---------------------------------------------------------

# Re-initialize Model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)
model.config.id2label = {0: "INVALID", 1: "VALID"}
model.config.label2id = {"INVALID": 0, "VALID": 1}

# Calculate class distribution and dynamic positive weight
train_labels = encoded_train["labels"]
num_pos = sum(train_labels)
num_neg = len(train_labels) - num_pos

# Standard pos_weight for BCEWithLogitsLoss: num_neg / num_pos
current_pos_weight = float(num_neg) / num_pos if num_pos > 0 else 1.0

print(f"Num training documents: {len(encoded_train)}")
print(f"Positive ratio: {num_pos/len(encoded_train):.2%}")
print(f"Calculated pos_weight: {current_pos_weight:.2f}")

# Update Training Arguments
training_args = TrainingArguments(
    output_dir=str(CHECKPOINT_DIR),
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_steps=50,
    fp16=False,
    bf16=torch.cuda.is_available(),  # ModernBERT-base is optimized for bfloat16
    save_total_limit=1,
    save_only_model=True,
    warmup_steps=max(1, int(0.1 * (len(encoded_train) // (BATCH_SIZE * GRAD_ACCUM_STEPS)) * EPOCHS))
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

trainer = WeightedLossTrainer(
    model=model,
    args=training_args,
    train_dataset=encoded_train,
    eval_dataset=encoded_val,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
    data_collator=data_collator,
    pos_weight=current_pos_weight
)

if trainer.is_world_process_zero():
    shutil.rmtree(CHECKPOINT_DIR, ignore_errors=True)
    shutil.rmtree(STAGING_DIR, ignore_errors=True)

try:
    trainer.train()

    if trainer.is_world_process_zero():
        tokenizer.tokenizer_class = "PreTrainedTokenizerFast"
        trainer.save_model(str(STAGING_DIR))
        tokenizer.save_pretrained(str(STAGING_DIR))
        (STAGING_DIR / "training_provenance.json").write_text(
            json.dumps(
                {
                    "base_model": MODEL_NAME,
                    "input_file": str(Path(ARGS.input_file)),
                    "training_records": len(train_df),
                    "weak_label_validation_records": len(val_df),
                    "max_length": MAX_LENGTH,
                    "batch_size": BATCH_SIZE,
                    "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
                    "epochs": EPOCHS,
                    "learning_rate": LEARNING_RATE,
                    "seed": ARGS.seed,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        shutil.rmtree(FINAL_DIR, ignore_errors=True)
        STAGING_DIR.replace(FINAL_DIR)
        print(f"Saved best model and tokenizer to {FINAL_DIR}")

    print("\nFinal Evaluation...")
    eval_results = trainer.evaluate()

    print("\n" + "=" * 30)
    print("FINAL RESULTS")
    print("-" * 30)
    for key, value in eval_results.items():
        print(f"{key}: {value:.4f}")
    print("=" * 30)

    print("\nTraining complete!")
finally:
    if trainer.is_world_process_zero():
        shutil.rmtree(CHECKPOINT_DIR, ignore_errors=True)
        shutil.rmtree(STAGING_DIR, ignore_errors=True)
