This guide covers the PEFT configurations used in training-zoo for both encoder and decoder models across different argument mining tasks.

## Overview

Parameter-Efficient Fine-Tuning (PEFT) allows us to adapt large pre-trained models with minimal computational resources by training only a small subset of parameters. We primarily use **LoRA (Low-Rank Adaptation)** across all our models.

## LoRA Configuration by Model Type

### Encoder Model

#### ModernBERT Configuration
```python
peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,        # Sequence Classification
    inference_mode=False,
    r=8,                               # Rank of adaptation
    lora_alpha=32,                     # LoRA scaling parameter
    lora_dropout=0.1,                  # Dropout for LoRA layers
    target_modules=["Wqkv", "Wo", "Wi"],  # Attention and MLP layers
    bias="none",
)
```

**Target Modules Explained:**
- `Wqkv`: Query, Key, Value projection in attention
- `Wo`: Output projection in attention  
- `Wi`: Inner projection in MLP layers


### Decoder Model (Causal Language Modeling)

#### TinyLlama Configuration
```python
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,      # Causal Language Modeling
    inference_mode=False,
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"],  # Query and Value projections only
    bias="none",
)
```

**Why only q_proj and v_proj?**
- Targeting fewer modules reduces memory usage
- Query and Value projections are most impactful for adaptation
- Provides good balance between efficiency and performance

## Multi-Task Training Architecture

### Encoder Multi-Task Approach
Encoder models use **shared backbone + task-specific heads**:

```python
TASKS = {
    "adu_identification": {
        "num_labels": 2,  # Yes/No - contains ADU
        "id2label": {0: "No", 1: "Yes"},
        "label2id": {"No": 0, "Yes": 1}
    },
    "adu_classification": {
        "num_labels": 2,  # claim or premise
        "id2label": {0: "claim", 1: "premise"},
        "label2id": {"claim": 0, "premise": 1}
    },
    "stance_classification": {
        "num_labels": 2,  # pro or con
        "id2label": {0: "con", 1: "pro"},
        "label2id": {"con": 0, "pro": 1}
    },
    "relationship_identification": {
        "num_labels": 2,  # supportive or contradictory
        "id2label": {0: "contradictory", 1: "supportive"},
        "label2id": {"contradictory": 0, "supportive": 1}
    }
}
```

Each task gets its own model with separate classification heads while sharing the base encoder.

### Decoder Instruction-Based Approach
Decoder models use **unified instruction-based multi-task training**:

```python
# Task 1: ADU Identification
{
    "instruction": "Identify whether the following text contains an Argumentative Discourse Unit (ADU)...",
    "input": f"Text: {text}",
    "output": "Yes, this text contains an ADU. It functions as a claim in an argument."
}

# Task 2: ADU Classification  
{
    "instruction": "Classify the following Argumentative Discourse Unit (ADU) as either a claim or premise...",
    "input": f"ADU: {text}",
    "output": "This ADU is a claim."
}

# Task 3: Stance Classification
{
    "instruction": "Determine if the premise supports or counters the given claim.",
    "input": f"Claim: {claim}\nPremise: {premise}",
    "output": f"{stance}"  # "pro" or "con"
}

# Task 4: Relationship Identification
{
    "instruction": "Identify the relationship between the following claim and premise...",
    "input": f"Claim: {claim}\nPremise: {premise}",
    "output": f"The premise {'supports' if stance == 'pro' else 'counters'} the claim..."
}
```

## Quantization Settings

### QLoRA for Decoder Models
We use 4-bit quantization to reduce memory usage:

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,      # Double quantization for extra compression
    bnb_4bit_quant_type="nf4",           # NormalFloat4 quantization
    bnb_4bit_compute_dtype=torch.float16  # Use FP16 for computations
)
```

### Memory Optimization
- **Encoder models**: No quantization (smaller models)
- **Decoder models**: 4-bit quantization + LoRA
- **Gradient accumulation**: Used to simulate larger batch sizes

## Training Parameters

### Encoder Training Arguments
```python
training_args = TrainingArguments(
    output_dir=f"./argument-mining-modernbert-{task}",
    num_train_epochs=3,
    per_device_train_batch_size=16,     # Higher batch size possible
    learning_rate=2e-5,                 # Standard for BERT-style models
    weight_decay=0.01,
    logging_steps=20,
    save_strategy="epoch",
    warmup_ratio=0.1,                   # 10% warmup
    eval_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy"
)
```

### Decoder Training Arguments  
```python
training_args = TrainingArguments(
    output_dir="models/" + model_id,
    num_train_epochs=3,
    per_device_train_batch_size=4,      # Smaller due to memory constraints
    gradient_accumulation_steps=4,      # Effective batch size = 4*4=16
    learning_rate=1e-4,                 # Lower for stability
    weight_decay=0.05,
    logging_steps=20,
    save_strategy="epoch",
    warmup_ratio=0.03,                  # 3% warmup
    lr_scheduler_type="cosine",         # Cosine decay schedule
    fp16=True,                          # Mixed precision training
    eval_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    remove_unused_columns=False
)
```

## Key Differences: Encoder vs Decoder PEFT

| Aspect | Encoder Models | Decoder Models |
|--------|----------------|----------------|
| **Task Type** | `SEQ_CLS` | `CAUSAL_LM` |
| **Training Approach** | Multi-task with separate heads | Instruction-based unified model |
| **Target Modules** | Attention + MLP layers | Query + Value projections only |
| **Quantization** | None | 4-bit QLoRA |
| **Batch Size** | Larger (16) | Smaller (4) + gradient accumulation |
| **Learning Rate** | Higher (2e-5) | Lower (1e-4) |
| **Memory Usage** | Lower | Higher (but reduced with quantization) |


## Troubleshooting Common Issues

### Memory Issues
1. **Reduce batch size** and increase gradient accumulation
2. **Enable gradient checkpointing:**
   ```python
   model.gradient_checkpointing_enable()
   ```
3. **Use deeper quantization** (8-bit instead of 4-bit)

### Training Instability  
1. **Lower learning rate** (especially for decoder models)
2. **Increase warmup ratio**
3. **Add weight decay** to prevent overfitting
4. **Use cosine learning rate schedule**