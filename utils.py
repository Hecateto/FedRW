import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from torch import nn
from torch.utils.data import Dataset
import torch
import numpy as np
import csv
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from torch.nn.utils import clip_grad_norm_
from datasets import load_dataset, concatenate_datasets
from config import *    # Import parameters from config.py

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Datasets Handling
ds_path = "./datasets/"

def haiku_to_list(dataset_path=ds_path):
    """Haiku Dataset"""
    haiku_path = os.path.join(dataset_path, "haiku.csv")
    haiku_list = []
    with open(haiku_path, encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        for row in csv_reader:
            haiku_str = f"{row[2]}"
            haiku_list.append(haiku_str)
    np.random.shuffle(haiku_list)
    if MODEL_NAME == "distilgpt2":
        return haiku_list[:50000]
    else:
        return haiku_list[:5000]

def jokes_to_list(dataset_path=ds_path):
    """Short Jokes Dataset"""
    short_jokes_path = os.path.join(dataset_path, "shortjokes.csv")
    joke_list = []
    with open(short_jokes_path, encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        for row in csv_reader:
            joke_str = f"{row[1]}"
            joke_list.append(joke_str)
    # shuffle the list
    np.random.shuffle(joke_list)
    return joke_list[:10000]

def rotten_to_list(dataset_path=ds_path):
    """Rotten Tomatoes Dataset"""
    dataset = load_dataset("rotten_tomatoes")
    combined_dataset = concatenate_datasets([dataset["train"], dataset["validation"], dataset["test"]])
    rotten_list = []
    for data in combined_dataset:
        rotten_list.append(data["text"])
    np.random.shuffle(rotten_list)
    if MODEL_NAME == "distilgpt2":
        return rotten_list[:50000]
    else:
        return rotten_list[:5000]

def imdb_to_list(dataset_path=ds_path):
    """IMDB Dataset"""
    imdb_path = os.path.join(dataset_path, "imdb.csv")
    imdb_list = []
    with open(imdb_path, encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        for row in csv_reader:
            imdb_str = f"{row[0]}"
            imdb_list.append(imdb_str)
    np.random.shuffle(imdb_list)
    return imdb_list[:10000]

def poetry_to_list(dataset_path=ds_path):
    """Poetry Dataset"""
    poetry_path = os.path.join(dataset_path, "poetry.csv")
    poetry_list = []
    with open(poetry_path, encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        for row in csv_reader:
            poetry_str = f"{row[2]}"
            poetry_list.append(poetry_str)
    poetry_list = poetry_list[1:]
    np.random.shuffle(poetry_list)
    return poetry_list[:50000]

def sonnets_to_list(dataset_path=ds_path):
    """Sonnets Dataset"""
    sonnets_path = os.path.join(dataset_path, "sonnets.csv")
    sonnets_list = []
    with open(sonnets_path, encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        for row in csv_reader:
            sonnet_str = f"{row[2]}"
            sonnets_list.append(sonnet_str)
    sonnets_list = sonnets_list[1:]
    np.random.shuffle(sonnets_list)
    return sonnets_list[:50000]

def shakespeare_to_list(dataset_path=ds_path):
    """Plays Dataset"""
    dataset = load_dataset("Trelis/tiny-shakespeare")
    train_set = dataset["train"]
    test_set = dataset["test"]
    combined_set = concatenate_datasets([train_set, test_set])
    shakespeare_list = []
    for data in combined_set:
        shakespeare_list.append(data["Text"])
    np.random.shuffle(shakespeare_list)
    return shakespeare_list[:50000]

def get_text_dataset(dataset_name):
    """Load specified text dataset."""
    if dataset_name == "Haiku":
        data = haiku_to_list()
    elif dataset_name == "Jokes":
        data = jokes_to_list()
    elif dataset_name == "Rotten":
        data = rotten_to_list()
    elif dataset_name == "IMDB":
        data = imdb_to_list()
    elif dataset_name == "Poetry":
        data = poetry_to_list()
    elif dataset_name == "Sonnets":
        data = sonnets_to_list()
    elif dataset_name == "Shakespeare":
        data = shakespeare_to_list()
    return data

class TextDataset(Dataset):
    """Custom dataset for text data to be used with DataLoader."""
    def __init__(self, data, tokenizer, sample_weights=None):
        self.tokenizer = tokenizer
        self.input_ids = []
        self.attn_masks = []
        self.sample_weights = []
        self.data = data

        for i, text in enumerate(self.data):
            encodings_dict = tokenizer(
                BOS_TOKEN + text + EOS_TOKEN,   # text, depending on the tokenizer
                truncation=True,
                max_length=MAX_SEQ_LEN,
                padding="max_length",
            )

            self.input_ids.append(torch.tensor(encodings_dict["input_ids"]))
            self.attn_masks.append(torch.tensor(encodings_dict["attention_mask"]))

            # Sample weights
            if sample_weights is not None:
                self.sample_weights.append(sample_weights[i])
            else:
                self.sample_weights.append(1.0)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.attn_masks[idx], torch.tensor(self.sample_weights[idx], dtype=torch.float32)

# FedAvg Local Training
def train_client(
        client_model,
        client_data_loader,
        client_id,
        round,
        loss_reweight=True
):

    client_model.train()
    client_model.to(device)

    optimizer = AdamW(client_model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

    total_steps = ROUNDS * EPOCHS * len(client_data_loader)
    completed_steps = round * EPOCHS * len(client_data_loader)
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )

    # Advance scheduler to current round
    # for _ in range(completed_steps):
    #     scheduler.step()
    scheduler.last_epoch = completed_steps - 1

    total_train_loss = 0

    for epoch in range(EPOCHS):
        epoch_loss = 0
        print(f"Client {client_id} - Round {round}, Epoch {epoch}/{EPOCHS}")

        optimizer.zero_grad()

        for idx, data in enumerate(client_data_loader):
            input_ids, attn_masks, sample_weights = (d.to(device) for d in data)
            optimizer.zero_grad()

            outputs = client_model(
                input_ids=input_ids,
                attention_mask=attn_masks
            )

            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., 1:].contiguous()

            loss_fn = nn.CrossEntropyLoss(reduction='none')
            token_loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            token_loss = token_loss.view(shift_labels.size())

            if loss_reweight:
                sample_loss = token_loss.mean(dim=1)
                loss = (sample_loss * sample_weights).sum() / (sample_weights.sum() + 1e-8)
            else:
                loss = token_loss.mean()

            # gradient accumulation
            loss /= GRADIENT_ACCUMULATION_STEPS
            loss.backward()

            if (idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0 or idx == len(client_data_loader) - 1:
                clip_grad_norm_(client_model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            epoch_loss += loss.item()

        avg_epoch_loss = epoch_loss / len(client_data_loader)
        total_train_loss += avg_epoch_loss

    avg_total_loss = total_train_loss / EPOCHS

    print(
        f"\nClient {client_id} in round {round} has average training loss of {avg_total_loss}\n"
    )

    return avg_total_loss

# Test Perplexity Evaluation
def compute_test_perplexity(model, test_data_loader):
    model.eval()
    model.to(device)

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in test_data_loader:
            input_ids, attn_masks = batch[0].to(device), batch[1].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attn_masks, labels=input_ids)
            loss = outputs.loss

            batch_size = input_ids.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            del input_ids, attn_masks, outputs, loss
            torch.cuda.empty_cache()

    if total_samples == 0:
        return float('inf')

    avg_loss = total_loss / total_samples

    if avg_loss > 80.0:
        return float('inf')

    perplexity = torch.exp(torch.tensor(avg_loss, device=device))

    torch.cuda.empty_cache()
    return perplexity.item()
