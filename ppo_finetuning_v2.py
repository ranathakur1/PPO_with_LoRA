import torch
from transformers import AutoTokenizer
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from peft import LoraConfig
from datasets import Dataset
import os

# ----------------------------
# Tokenizer
# ----------------------------
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# ----------------------------
# LoRA config
# ----------------------------
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["c_attn", "c_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# ----------------------------
# Model (LM + Value Head + LoRA)
# ----------------------------
model = AutoModelForCausalLMWithValueHead.from_pretrained(
    "gpt2",
    peft_config=lora_config,
)

# ----------------------------
# PPO config
# ----------------------------
ppo_config = PPOConfig(
    model_name="gpt2",
    learning_rate=1e-5,
    batch_size=1,
    mini_batch_size=1,
    gradient_accumulation_steps=1,
)

# ----------------------------
# PPO trainer
# ----------------------------
ppo_trainer = PPOTrainer(
    config=ppo_config,
    model=model,
    tokenizer=tokenizer,
)

# ----------------------------
# Dataset (tone-sensitive prompts)
# ----------------------------
dataset = Dataset.from_dict({
    "prompt": [
        "Ask someone to explain reinforcement learning.",
        "Ask for an explanation of PPO.",
        "Request help understanding PPO politely."
    ]
})

# ----------------------------
# Reward function (Request > Order)
# ----------------------------
def reward_fn(responses):
    rewards = []

    request_phrases = [
        "please",
        "could you",
        "can you",
        "would you",
        "may i",
        "i would like",
        "i'd like"
    ]

    ordering_phrases = [
        "explain",
        "tell me",
        "give me",
        "do this",
        "now",
        "immediately",
        "must"
    ]

    for r in responses:
        r_lower = r.lower()
        reward = 0.0

        # Reward polite / requesting language
        if any(p in r_lower for p in request_phrases):
            reward += 2.0

        # Penalize commanding / ordering language
        if any(p in r_lower for p in ordering_phrases):
            reward -= 1.5

        # Small length penalty to prevent verbosity hacks
        #reward -= 0.05 * len(r.split())

        rewards.append(torch.tensor(reward, dtype=torch.float32)) # converting rewards to tensors

    return rewards

# ----------------------------
# Training loop
# ----------------------------
device = next(model.parameters()).device

for batch in dataset:
    query = batch["prompt"]

    query_tensor = tokenizer(
        query,
        return_tensors="pt"
    ).input_ids[0].to(device)

    response_tensor = ppo_trainer.generate(
        query_tensor,
        max_new_tokens=40,
        do_sample=True,
        top_k=50,
        top_p=0.95,
    )

    response = tokenizer.decode(
        response_tensor[0],
        skip_special_tokens=True
    )

    rewards = reward_fn([response])

    #Feed reward back to PPO trainer for optimization
    ppo_trainer.step(
        [query_tensor],
        [response_tensor[0]],
        rewards
    )

    print("\n-------------------------------")
    print(f"PROMPT  : {query}")
    print(f"RESPONSE: {response}")
    print(f"REWARD  : {rewards[0].item():.2f}")

save_dir = "ppo_lora_gpt2"
os.makedirs(save_dir, exist_ok=True)
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"\nModel saved to {save_dir}")
