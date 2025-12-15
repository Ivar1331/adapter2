import torch
import config
from transformers import AutoTokenizer
from adapters import AutoAdapterModel , AdapterConfig
from adapters.composition import Stack

print("Initializing Inference...")

tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
model = AutoAdapterModel.from_pretrained(config.MODEL_NAME)

print(f"Loading Language Adapter from {config.FINAL_LANG_ADAPTER_PATH}...")
lang_config = AdapterConfig.load("pfeiffer+inv")
model.load_adapter(config.FINAL_LANG_ADAPTER_PATH, load_as = config.TASK_ADAPTER_NAME)

print(f"Loading Task adapter from {config.FINAL_TASK_ADAPTER_PATH}...")
model.load_adapter(config.FINAL_TASK_ADAPTER_PATH , load_as=config.TASK_ADAPTER_NAME)

model.load_adapter(
    "./final_hindi_adapter",       # Path where you saved it in Script 1
    config=lang_config,            # Config used
    load_as="hindi_lang"           # Name to give it in memory
)

model.active_adapters = Stack(config.LANG_ADAPTER_NAME, config.TASK_ADAPTER_NAME)

model.to(config.DEVICE)
print(f"MODEl ready on {config.DEVICE}")

def predict(text):
    inputs = tokenizer(text , return_tensors = "pt").to(config.DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    predicted_id = logits.argmax().item()

    return "POSITIVE" if predicted_id ==1 else "NEGATIVE"

test_sentences = [
    "यह फिल्म बहुत अच्छी थी",   
    "यह बकवास है",
]

print("-" *30)
for sentence in test_sentences:
    result = predict(sentence)
    print(f"Text: {sentence} | Prediction:{result}")
print("-" *30)
