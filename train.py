import os
import math
import random
import time
from collections import defaultdict
from copy import deepcopy
from config import *
from utils import TextDataset, train_client, compute_test_perplexity, get_text_dataset
os.environ["HF_HOME"] = CACHE_PATH
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

# Set all seeds
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME, bos_token=BOS_TOKEN, eos_token=EOS_TOKEN, pad_token=PAD_TOKEN
)
config = AutoConfig.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
    # torch_dtype="auto",
    # device_map="auto",
    attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager"
)

model.resize_token_embeddings(len(tokenizer)).to(device)

os.makedirs(MODEL_PATH, exist_ok=True)
os.makedirs(MODEL_CACHE, exist_ok=True)

# Load dataset
dataset, _ = get_text_dataset(DATASET)
full_data = list(set(dataset))
train_data, test_data = random_split(full_data, [1 - TEST_RATIO, TEST_RATIO])
train_set = TextDataset(data=train_data, tokenizer=tokenizer)
test_set = TextDataset(data=test_data, tokenizer=tokenizer)

# Implant duplicates
if DUPLICATE_RATE > 0:
    duplicates = np.random.choice(len(train_data), int(DUPLICATE_RATE * len(train_data)), replace=True)
    train_data = torch.utils.data.ConcatDataset([train_data, torch.utils.data.Subset(train_data, duplicates)])

# Split data among clients
base_size = len(train_data) // CLIENTS
client_splits = [base_size] * CLIENTS
client_splits[-1] += len(train_data) - sum(client_splits)  # Assign the remainder to the last client
client_data = random_split(train_data, client_splits)

client_data_list = []

for data in client_data:
    client_data_list.append(list(data))

# Sample reweighting
# directly compute weights to simulate secure weight computation in distributed scenarios
frequency_dict = defaultdict(int)
for subset in client_data:
    for text in subset:
        frequency_dict[text] += 1

weights = {text: 1 / (math.log(freq + 1) + 1e-6) for text, freq in frequency_dict.items()}

client_datasets = [
    TextDataset(data=list(client_data[i]), tokenizer=tokenizer,
                sample_weights=[weights[text] for text in client_data[i]])
    for i in range(CLIENTS)
]

client_loaders = [DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True) for ds in client_datasets]


# FedAvg Training

best_model, best_ppl = None, float('inf')
global_state_dict = deepcopy(model.state_dict())
MODEL_TAG = os.path.basename(MODEL_NAME.rstrip('/'))
print("MODEL TAG:", MODEL_TAG)
total_size = sum(len(loader.dataset) for loader in client_loaders)
print("total_samples", total_size)

import gc
# Create a shared model once
shared_client_model = AutoModelForCausalLM.from_config(
    model.config,
    torch_dtype=model.dtype,
    attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager"
).to(device)

for round in range(ROUNDS):

    aggregated_state_dict = {k: torch.zeros_like(v, device=device) for k, v in global_state_dict.items()}
    avg_loss = 0

    # Train the clients
    for client_idx, loader in enumerate(client_loaders):
        print(f"Client {client_idx} has samples: {len(loader.dataset)}")

        # Reuse the model
        shared_client_model.load_state_dict(global_state_dict)

        start = time.time()

        client_loss = train_client(
            shared_client_model,
            loader,
            client_idx,
            round,
            loss_reweight=True
        )

        end = time.time()
        print(f"Client {client_idx} round {round} took {end - start} seconds\n")

        avg_loss += client_loss

        # Aggregate model updates
        client_weight = len(loader.dataset) / total_size
        client_state_dict = shared_client_model.cpu().state_dict()

        for key in aggregated_state_dict:
            aggregated_state_dict[key] += client_state_dict[key].to(device) * client_weight

        # Clean up
        del client_state_dict
        torch.cuda.empty_cache()
        gc.collect()

    avg_loss /= CLIENTS
    print("\nAverage loss after round {} is {}\n".format(round, avg_loss))

    global_state_dict = deepcopy(aggregated_state_dict)
    model.load_state_dict(global_state_dict)
    torch.save({k: v.cpu() for k, v in global_state_dict.items()}, os.path.join(MODEL_CACHE, f"global_{DATASET}_{MODEL_TAG}.pt"))

    del aggregated_state_dict
    torch.cuda.empty_cache()
    gc.collect()

    # Evaluate
    model.eval()
    with torch.no_grad():
        current_train_ppl = compute_test_perplexity(model, DataLoader(train_set, batch_size=16, shuffle=False))
        current_test_ppl = compute_test_perplexity(model, DataLoader(test_set, batch_size=16, shuffle=False))

    print(f"Perplexity after round {round} on train set is {current_train_ppl}")
    print(f"Perplexity after round {round} on test set is {current_test_ppl}")

    if current_test_ppl < best_ppl:
        best_ppl = current_test_ppl
        best_model = model.state_dict()  # no deepcopy
        torch.save({k: v.cpu() for k, v in best_model.items()}, f"{MODEL_PATH}/best_model_{DATASET}_{MODEL_TAG}_RW.pt")
