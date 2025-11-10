"""
Configuration file for federated learning experiments with various language models.
"""

"""
LLMs used for training:
"gpt2-large", "distilgpt2"
"Qwen/Qwen3-0.6B", "Qwen/Qwen2.5-0.5B-Instruct", "meta-llama/Llama-3.2-1B-Instruct"
"Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct"
"""
MODEL_NAME = "distilgpt2"

"""
Parameters defined:
batch size;
gradient accumulation steps;
learning rate;
percentage of duplicates added into the train set (0.0 ~ 1.0);
max sequence length;
epochs;
clients in FL;
rounds in FL;
special tokens;
dataset (Haiku, Jokes, Rotten, IMDB, Shakespeare, Sonnets, Poetry);
test ratio (80/20 train/test split);
random seed;
paths for cache and models.
"""

BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 1
LEARNING_RATE = 5e-5
DUPLICATE_RATE = 0.3
MAX_SEQ_LEN = 400
EPOCHS = 2
CLIENTS = 10
ROUNDS = 5
EOS_TOKEN = "<|endoftext|>"
BOS_TOKEN = "<|startoftext|>"
PAD_TOKEN = "<|pad|>"

DATASET = "Sonnets"
TEST_RATIO = 0.2
SEED = 123

CACHE_PATH = ''
MODEL_PATH = ''
MODEL_CACHE = ''