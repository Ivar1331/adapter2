import torch

MODEL_NAME = "xlm-roberta-base"

OUTPUT_DIR_LANG = "./output_language_adapter"
OUTPUT_DIR_TASK = "./output_task_adapter"
FINAL_LANG_ADAPTER_PATH = "./final_hindi_adapter"
FINAL_TASK_ADAPTER_PATH="./final_sentiment_adapter"

LANG_ADAPTER_NAME = "hindi_lang"
TASK_ADAPTER_NAME = "sentiment_task"
SOURCE_LANG_ADAPTER_NAME= "en"

BATCH_SIZE = 8
LEARNING_RATE = 1e-4
EPOCHS = 5
USE_MPS = False
DEVICE = "cpu"
