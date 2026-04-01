"""
finetune.py
Fine-tunes a seq2seq model on the ASSET dataset using HuggingFace Seq2SeqTrainer.

Default model: t5-base (~220M params) — fits comfortably on an 8GB GPU.
To use PEGASUS instead, pass --model google/pegasus-xsum and reduce --batch_size to 4.

Usage:
    # Fine-tune with defaults (t5-base, 3 epochs)
    python finetune.py

    # Custom run
    python finetune.py --model google/pegasus-xsum --epochs 5 --batch_size 4

    # After training, evaluate the saved checkpoint
    python evaluate.py --model ./output/checkpoint-best --label "Fine-tuned T5"
"""

import argparse
import os

import numpy as np
import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    
    Seq2SeqTrainingArguments,
)
from datasets import Dataset

from data_loader import load_asset


# --------------------------------------------------------------------------- #
# Defaults                                                                    #
# --------------------------------------------------------------------------- #

DEFAULT_MODEL      = "t5-base"
DEFAULT_OUTPUT_DIR = "./output"
DEFAULT_EPOCHS     = 3
DEFAULT_BATCH_SIZE = 8       # safe for t5-base on RTX 4060 (8GB)
DEFAULT_MAX_INPUT  = 128
DEFAULT_MAX_TARGET = 128
DEFAULT_LR         = 5e-5


# --------------------------------------------------------------------------- #
# Tokenization                                                                 #
# --------------------------------------------------------------------------- #

def build_tokenize_fn(tokenizer, model_name: str, max_input: int, max_target: int):
    """
    Returns a tokenization function compatible with HuggingFace datasets.
    T5 requires a task prefix; other models use the raw sentence.
    """
    use_prefix = "t5" in model_name.lower()

    def tokenize(batch):
        if use_prefix:
            inputs = ["simplify: " + s for s in batch["original"]]
        else:
            inputs = batch["original"]

        model_inputs = tokenizer(
            inputs,
            max_length=max_input,
            truncation=True,
            padding=False,   # DataCollator handles padding dynamically
        )

        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                batch["simplification"],
                max_length=max_target,
                truncation=True,
                padding=False,
            )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return tokenize


# --------------------------------------------------------------------------- #
# Metrics                                                                     #
# --------------------------------------------------------------------------- #

def build_compute_metrics(tokenizer):
    """
    Returns a compute_metrics function for Seq2SeqTrainer.
    Uses SARI as the primary signal; also reports BLEU and FKGL.

    Note: compute_metrics receives token ids — we decode them first.
    SARI needs the original sentences, which aren't available inside
    compute_metrics, so we fall back to BLEU for live training callbacks
    and compute full SARI separately after training via evaluate.py.
    """
    from easse.bleu import corpus_bleu

    def compute_metrics(eval_preds):
        preds, labels = eval_preds

        # Replace -100 (padding label) with pad_token_id before decoding
        preds  = np.where(preds  != -100, preds,  tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_preds  = tokenizer.batch_decode(preds,  skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Strip whitespace
        decoded_preds  = [p.strip() for p in decoded_preds]
        decoded_labels = [l.strip() for l in decoded_labels]

        # BLEU against single reference (fast, available during training)
        bleu = corpus_bleu(
            sys_sents=decoded_preds,
            refs_sents=[decoded_labels],
        )

        return {"bleu": round(bleu, 4)}

    return compute_metrics


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def main(args):
    print(f"\n{'='*60}")
    print(f"Fine-tuning: {args.model}")
    print(f"Epochs: {args.epochs} | Batch size: {args.batch_size} | LR: {args.lr}")
    print(f"Output: {args.output_dir}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------ #
    # 1. Load data                                                         #
    # ------------------------------------------------------------------ #
    df_train, df_test = load_asset()

    # HuggingFace Dataset expects dicts
    train_dataset = Dataset.from_pandas(df_train[["original", "simplification"]])

    # For validation we use the first reference of each test sentence
    val_data = {
        "original":       df_test["original"].tolist(),
        "simplification": [refs[0] for refs in df_test["simplifications"].tolist()],
    }
    val_dataset = Dataset.from_dict(val_data)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")

    # ------------------------------------------------------------------ #
    # 2. Tokenizer & model                                                 #
    # ------------------------------------------------------------------ #
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model     = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    tokenize_fn = build_tokenize_fn(
        tokenizer, args.model, args.max_input, args.max_target
    )

    train_dataset = train_dataset.map(tokenize_fn, batched=True, remove_columns=["original", "simplification"])
    val_dataset   = val_dataset.map(tokenize_fn,   batched=True, remove_columns=["original", "simplification"])

    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,  # improves GPU efficiency
    )

    # ------------------------------------------------------------------ #
    # 3. Training arguments                                              #
    # ------------------------------------------------------------------ #
    # fp16 only on CUDA; avoids crashes on CPU-only machines
    use_fp16 = torch.cuda.is_available()

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        weight_decay=0.01,
        fp16=use_fp16,
        predict_with_generate=True,         # needed for seq2seq BLEU evaluation
        generation_max_length=args.max_target,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_steps=50,
        save_total_limit=2,                 # keep only last 2 checkpoints
        report_to="none",                   # disable wandb/tensorboard by default
    )

    # ------------------------------------------------------------------ #
    # 4. Trainer                                                         #
    # ------------------------------------------------------------------ #
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=build_compute_metrics(tokenizer),
    )

    # ------------------------------------------------------------------ #
    # 5. Train                                                           #
    # ------------------------------------------------------------------ #
    print("\nStarting training...")
    trainer.train()

    # Save final model
    best_path = os.path.join(args.output_dir, "checkpoint-best")
    trainer.save_model(best_path)
    tokenizer.save_pretrained(best_path)
    print(f"\nBest model saved to: {best_path}")

    # ------------------------------------------------------------------ #
    # 6. Reminder: evaluate with SARI                                    #
    # ------------------------------------------------------------------ #
    print("\nTraining complete.")
    print("To evaluate with SARI/BLEU/FKGL, run:")
    print(f"  python evaluate.py --model {best_path} --label 'Fine-tuned {args.model}'")


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune a seq2seq model for text simplification.")
    parser.add_argument("--model",      type=str,   default=DEFAULT_MODEL,      help="HuggingFace model ID")
    parser.add_argument("--output_dir", type=str,   default=DEFAULT_OUTPUT_DIR, help="Where to save checkpoints")
    parser.add_argument("--epochs",     type=int,   default=DEFAULT_EPOCHS,     help="Number of training epochs")
    parser.add_argument("--batch_size", type=int,   default=DEFAULT_BATCH_SIZE, help="Per-device batch size")
    parser.add_argument("--lr",         type=float, default=DEFAULT_LR,         help="Learning rate")
    parser.add_argument("--max_input",  type=int,   default=DEFAULT_MAX_INPUT,  help="Max input token length")
    parser.add_argument("--max_target", type=int,   default=DEFAULT_MAX_TARGET, help="Max target token length")
    args = parser.parse_args()

    main(args)