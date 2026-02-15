from peft import PeftModel
import torch
from transformers import AutoTokenizer
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
import os

save_dir="C:\\code\\ppo_tuning\\ppo_lora_gpt2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load base model
model_infer = AutoModelForCausalLMWithValueHead.from_pretrained("gpt2")

# Load LoRA weights
model_infer = PeftModel.from_pretrained(model_infer, save_dir)
model_infer.eval()
model_infer.to(device)

#load tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token


def generate_response(prompt, max_tokens=50, top_k=50, top_p=0.95):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    output_ids = model_infer.base_model.generate(
        input_ids,
        max_new_tokens=max_tokens,
        do_sample=True,
        top_k=top_k,
        top_p=top_p
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

# Example inference
test_prompt = "explain PPO in simple words?"
response = generate_response(test_prompt)
print("\n--- Inference ---")
print("Prompt  :", test_prompt)
print("Response:", response)