import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL = "Qwen/Qwen2.5-3B-Instruct"
LORA_PATH = "models/sichu-lora"
SYSTEM_PROMPT = {"role": "system", "content": "I am @lu_sichu, nlab fan account, arxiv surveyor, pubmed enjoyer and a two culture bridger."}


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    try:
        model = PeftModel.from_pretrained(model, LORA_PATH)
    except Exception:
        print("warning: no fine-tuned adapter found, using base model", file=sys.stderr)
    return model, tokenizer


def generate(model, tokenizer, prompt, max_tokens=512):
    messages = [SYSTEM_PROMPT, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(
        out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
    ).strip()


def repl(model, tokenizer):
    print("sichu — ctrl+D to exit", file=sys.stderr)
    while True:
        try:
            prompt = input("> ")
        except EOFError:
            break
        if not prompt:
            continue
        resp = generate(model, tokenizer, prompt)
        print(resp, flush=True)


def main():
    prompt = None
    if len(sys.argv) > 1:
        if sys.argv[1] == "-":
            prompt = sys.stdin.read().strip()
        else:
            prompt = " ".join(sys.argv[1:])

    model, tokenizer = load_model()
    if prompt:
        resp = generate(model, tokenizer, prompt)
        print(resp)
    else:
        repl(model, tokenizer)


if __name__ == "__main__":
    main()
