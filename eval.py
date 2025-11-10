import os
from config import *
from utils import TextDataset, get_text_dataset, compute_test_perplexity
os.environ["HF_HOME"] = CACHE_PATH
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from transformers import AutoModelForCausalLM, AutoTokenizer

# Set all seeds
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

def evaluate_model(model_path, tokenizer_obj, test_data_loader, device):

    print(f"\n Start: Evaluating Model: {model_path}")

    try:
        print(f"Loading model: {model_path}")

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
            # device_map="auto",
            attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager"
        )

        model.resize_token_embeddings(len(tokenizer_obj))

        print(f"Model loaded successfully: {model_path}")

        model.to(device)
        model.eval()

        ppl = compute_test_perplexity(model, test_data_loader)
        print(f"Model '{model_path}' Test Perplexity: {ppl}")
        return ppl

    except Exception as e:
        print(f"Error loading/evaluating model '{model_path}': {e}")
        return None

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, bos_token=BOS_TOKEN, eos_token=EOS_TOKEN, pad_token=PAD_TOKEN
    )

    dataset = get_text_dataset(DATASET)
    full_data = list(dataset)
    train_data, test_data = random_split(full_data, [1 - TEST_RATIO, TEST_RATIO])
    test_set = TextDataset(data=test_data, tokenizer=tokenizer)
    test_loader = DataLoader(test_set, batch_size=16, shuffle=False)

    model_paths = []

    res = {}

    for model_path in model_paths:
        if not os.path.exists(model_path):
             print(f"\n Model path not found: {model_path}")
             res[model_path] = "File not found"
             continue

        ppl = evaluate_model(model_path, tokenizer, test_loader, device)
        res[model_path] = ppl

    print("\n --- Final Evaluation Results ---")
    for path, ppl in res.items():
        print(f" Model '{path}': Perplexity = {ppl}")

if __name__ == "__main__":
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    main()