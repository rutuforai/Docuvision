"""
fine_tune_layoutlmv3.py

Fine-tunes LayoutLMv3 on invoice domain data.
Expects a HuggingFace dataset with 'image', 'tokens', 'bboxes', 'ner_tags' columns.

Usage:
    python fine_tune_layoutlmv3.py --dataset path/to/dataset --epochs 30

The trained model gets saved to --output_dir and can be loaded in layout.py
by changing MODEL_NAME to point to the local path.
"""

import argparse
from loguru import logger

from transformers import (
    LayoutLMv3ForTokenClassification,
    AutoProcessor,
    Trainer,
    TrainingArguments,
    default_data_collator,
)
from datasets import load_dataset


# invoice-specific NER labels
LABEL_LIST = [
    "O",
    "B-VENDOR", "I-VENDOR",
    "B-DATE", "I-DATE",
    "B-TOTAL", "I-TOTAL",
    "B-INVOICE_NO", "I-INVOICE_NO",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="microsoft/layoutlmv3-base")
    parser.add_argument("--dataset", required=True, help="path to HuggingFace dataset")
    parser.add_argument("--output_dir", default="./models/layoutlmv3-invoice")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    id2label = {i: l for i, l in enumerate(LABEL_LIST)}
    label2id = {l: i for i, l in enumerate(LABEL_LIST)}

    logger.info("loading processor from %s", args.model_name)
    processor = AutoProcessor.from_pretrained(args.model_name, apply_ocr=False)

    logger.info("loading model")
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        args.model_name,
        id2label=id2label,
        label2id=label2id,
    )

    logger.info("loading dataset from %s", args.dataset)
    try:
        dataset = load_dataset(args.dataset)
    except Exception as e:
        logger.error("failed to load dataset: %s", e)
        return

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=1000,
        warmup_ratio=0.1,
        evaluation_strategy="steps",
        save_strategy="steps",
        learning_rate=1e-5,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        fp16=True,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        run_name="layoutlmv3-invoice-finetune",
        report_to="mlflow",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        tokenizer=processor,
        data_collator=default_data_collator,
    )

    logger.info("starting training")
    trainer.train()

    logger.info("saving model to %s", args.output_dir)
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    logger.info("done")


if __name__ == "__main__":
    main()
