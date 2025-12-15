import config
from datasets import Dataset
from transformers import(
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    TrainingArguments
)
from adapters import AutoAdapterModel, AdapterConfig,AdapterTrainer

print(f"Loading base model : {config.MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
model = AutoAdapterModel.from_pretrained(config.MODEL_NAME)

adapter_config=AdapterConfig.load("pfeiffer+inv")
model.add_adapter(config.LANG_ADAPTER_NAME , config=adapter_config)
model.train_adapter(config.LANG_ADAPTER_NAME)

print(f"Added Language Adapter:{config.LANG_ADAPTER_NAME}")

raw_text = [
    "यह एक उदाहरण वाक्य है।", 
    "मशीन लर्निंग बहुत दिलचस्प है।", 
    "एडप्टर मॉडल बहुत तेज हैं।"
]
dataset = Dataset.from_dict({"text":raw_text})

def tokenize_function(examples):
    return tokenizer(examples["text"],truncation = True,max_length=128)

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer , mlm = True , mlm_probability = 0.15
)

training_args = TrainingArguments(
    output_dir = config.OUTPUT_DIR_LANG,
    learning_rate = config.LEARNING_RATE,
    num_train_epochs=config.EPOCHS,
    per_device_train_batch_size=config.BATCH_SIZE,
    overwrite_output_dir=True,
    remove_unused_columns=False,
    use_mps_device = config.USE_MPS
)

trainer = AdapterTrainer(
    model=model,
    args = training_args,
    train_dataset = tokenized_dataset,
    data_collator = data_collator
)

print("Starting Language Adapter Training...")
trainer.train()

model.save_adapter(config.FINAL_LANG_ADAPTER_PATH , config.LANG_ADAPTER_NAME)
print(f"Language Adapter saved to:{config.FINAL_LANG_ADAPTER_PATH}")