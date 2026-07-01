import torch
from datasets import load_dataset
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

load_dotenv()

MODEL = "Qwen/Qwen2.5-3B-Instruct"
DATASET = "indiraschka/degen"
OUTPUT = "models/sichu-lora"

SYSTEM_PROMPT = "I am @lu_sichu, nlab fan account, arxiv surveyor, pubmed enjoyer and a two culture bridger."

tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.padding_side = "right"
tokenizer.model_max_length = 2048


def format_messages(examples):
    texts = []
    for messages in examples["messages"]:
        for m in messages:
            if m["role"] == "system":
                m["content"] = SYSTEM_PROMPT
        texts.append(tokenizer.apply_chat_template(messages, tokenize=False))
    return {"text": texts}


def main():
    dataset = load_dataset(DATASET, split="train")
    dataset = dataset.map(format_messages, batched=True, remove_columns=["messages"])

    n_steps = len(dataset) // (4 * 8) * 2
    warmup_steps = int(n_steps * 0.03)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = SFTConfig(
        output_dir=OUTPUT,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        num_train_epochs=2,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=True,
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        gradient_checkpointing=True,
        report_to="wandb",
        run_name="sichu-lora",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        optim="adamw_torch",
        dataset_text_field="text",
        max_length=2048,
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=dataset,
        peft_config=lora_config,
    )

    trainer.train()
    trainer.save_model(OUTPUT)
    tokenizer.save_pretrained(OUTPUT)


if __name__ == "__main__":
    main()
