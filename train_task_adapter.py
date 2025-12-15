import config
from datasets import Dataset
from transformers import(
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainingArguments

)
from adapters import AutoAdapterModel , AdapterConfig,AdapterTrainer
from adapters.composition import Stack

print(f"Loading Base Model:{config.MODEL_NAME}...")
tokenizer=AutoTokenizer.from_pretrained(config.MODEL_NAME)
model = AutoAdapterModel.from_pretrained(config.MODEL_NAME)

model.add_adapter(config.TASK_ADAPTER_NAME, config="pfeiffer")

model.add_classification_head(
    config.TASK_ADAPTER_NAME,
    num_labels=2,
    id2label={0:"NEGATIVE" , 1:"POSITIVE"}

)

lang_config = AdapterConfig.load("pfeiffer+inv")
model.add_adapter(config.SOURCE_LANG_ADAPTER_NAME , config=lang_config)

model.train_adapter([config.TASK_ADAPTER_NAME])
model.active_adapters = Stack(config.SOURCE_LANG_ADAPTER_NAME , config.TASK_ADAPTER_NAME)

print(f"Training Stack Active: {model.active_adapters}")

task_data = {
    "text":["I love this movie!", "This is terrible.", "So amazing!", "Very bad."],
    "label":[1,0,1,0]
}
dataset = Dataset.from_dict(task_data)

def tokenize_function(examples):
    return tokenizer(examples["text"],truncation=True , max_length=128)

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

training_args = TrainingArguments(
    output_dir=config.OUTPUT_DIR_TASK,
    learning_rate=config.LEARNING_RATE,
    num_train_epochs=config.EPOCHS,
    per_device_train_batch_size=config.BATCH_SIZE,
    overwrite_output_dir=True,
    remove_unused_columns=False,
    use_mps_device=config.USE_MPS
)

trainer = AdapterTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorWithPadding(tokenizer)

)

print("Starting Task Adapter Training...")
trainer.train()

model.save_adapter(config.FINAL_TASK_ADAPTER_PATH ,config.TASK_ADAPTER_NAME)
print(f"Task Adapter saved to:{config.FINAL_TASK_ADAPTER_PATH}")