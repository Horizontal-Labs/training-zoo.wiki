This guide explains the multi-task learning architecture implemented in training-zoo for argument mining, covering both encoder and decoder model approaches.

## Overview

Our multi-task architecture trains models to perform four interconnected argument mining tasks simultaneously. The key difference is in how encoder and decoder models handle these tasks:

- **Encoder models**: Use separate task-specific classification heads with shared backbone
- **Decoder models**: Use instruction-based prompting with unified text generation

## The Four Core Tasks

### Task 1: ADU Identification
**Purpose**: Detect whether text contains an Argumentative Discourse Unit (ADU)

#### Encoder Approach (ModernBERT)
```python
# Task 1: ADU Identification (claim)
claim_adu_sample = {
    "task": "adu_identification",
    "text": row['claim'],
    "label": 1  # 1 for contains ADU
}

# Task 1: ADU Identification (premise)  
premise_adu_sample = {
    "task": "adu_identification",
    "text": row['premise'],
    "label": 1  # 1 for contains ADU
}
```

**Task Configuration:**
```python
"adu_identification": {
    "num_labels": 2,  # Yes/No - contains ADU
    "id2label": {0: "No", 1: "Yes"},
    "label2id": {"No": 0, "Yes": 1}
}
```

#### Decoder Approach (TinyLlama/Mistral)
```python
# Claims
claim_adu_sample = {
    "instruction": "Identify whether the following text contains an Argumentative Discourse Unit (ADU). An ADU is a span of text that serves as a claim or premise in an argument.",
    "input": f"Text: {row['claim']}",
    "output": "Yes, this text contains an ADU. It functions as a claim in an argument."
}

# Premises
premise_adu_sample = {
    "instruction": "Identify whether the following text contains an Argumentative Discourse Unit (ADU). An ADU is a span of text that serves as a claim or premise in an argument.",
    "input": f"Text: {row['premise']}",
    "output": "Yes, this text contains an ADU. It functions as a premise in an argument."
}
```

### Task 2: ADU Classification  
**Purpose**: Classify ADUs as either claims or premises

#### Encoder Approach
```python
# Task 2: ADU Classification (claim)
adu_class_sample_claim = {
    "task": "adu_classification",
    "text": row['claim'],
    "label": 0  # 0 for claim
}

# Task 2: ADU Classification (premise)
adu_class_sample_premise = {
    "task": "adu_classification",
    "text": row['premise'],
    "label": 1  # 1 for premise
}
```

**Task Configuration:**
```python
"adu_classification": {
    "num_labels": 2,  # claim or premise
    "id2label": {0: "claim", 1: "premise"},
    "label2id": {"claim": 0, "premise": 1}
}
```

#### Decoder Approach
```python
# For claims
adu_class_sample = {
    "instruction": "Classify the following Argumentative Discourse Unit (ADU) as either a claim or premise. A claim is the main point being argued, while a premise provides support or evidence.",
    "input": f"ADU: {row['claim']}",
    "output": "This ADU is a claim."
}

# For premises
adu_class_sample2 = {
    "instruction": "Classify the following Argumentative Discourse Unit (ADU) as either a claim or premise. A claim is the main point being argued, while a premise provides support or evidence.",
    "input": f"ADU: {row['premise']}",
    "output": "This ADU is a premise."
}
```

### Task 3: Stance Classification
**Purpose**: Determine if a premise supports (pro) or counters (con) a claim

#### Encoder Approach
```python
# Task 3: Stance Classification
stance_sample = {
    "task": "stance_classification",
    "text": f"{row['claim']} {row['premise']}",  # Using space as separator
    "label": 1 if row['stance'] == 'pro' else 0  # 1 for 'pro', 0 for 'con'
}
```

**Task Configuration:**
```python
"stance_classification": {
    "num_labels": 2,  # pro or con
    "id2label": {0: "con", 1: "pro"},
    "label2id": {"con": 0, "pro": 1}
}
```

#### Decoder Approach
```python
# Task 3: Stance Classification
stance_sample = {
    "instruction": "Determine if the premise supports or counters the given claim.",
    "input": f"Claim: {row['claim']}\nPremise: {row['premise']}",
    "output": f"{row['stance']}"  # Direct output: "pro" or "con"
}
```

### Task 4: Relationship Identification
**Purpose**: Identify and explain the argumentative relationship between claim and premise

#### Encoder Approach
```python
# Task 4: Relationship identification
relationship_sample = {
    "task": "relationship_identification",
    "text": f"{row['claim']} {row['premise']}",  # Using space as separator
    "label": 1 if row['stance'] == 'pro' else 0  # 1 for supportive, 0 for contradictory
}
```

**Task Configuration:**
```python
"relationship_identification": {
    "num_labels": 2,  # supportive or contradictory
    "id2label": {0: "contradictory", 1: "supportive"},
    "label2id": {"contradictory": 0, "supportive": 1}
}
```

#### Decoder Approach
```python
# Task 4: Relationship identification
relationship_sample = {
    "instruction": "Identify the relationship between the following claim and premise. Explain how they are connected in the argument structure.",
    "input": f"Claim: {row['claim']}\nPremise: {row['premise']}",
    "output": f"The premise {'supports' if row['stance'] == 'pro' else 'counters'} the claim. The relationship is {'supportive' if row['stance'] == 'pro' else 'contradictory'}, where the premise provides {'evidence for' if row['stance'] == 'pro' else 'evidence against'} the main argument."
}
```

## Data Multiplication Strategy

Both approaches multiply the training data by creating multiple samples per original data point:

### Original Data Structure
```python
debate_pairs = []
for i in range(len(claims_train)):
    debate_pairs.append({
        "claim": claims_train[i].text,
        "premise": premises_train[i].text,
        "stance": relationships_train[i],  # e.g., "stance_pro" or "stance_con"
    })
```

### Data Preprocessing
```python
# Remove 'stance_' prefix for simplicity
train_data['stance'] = train_data['stance'].str.replace('stance_', '')
```

### Sample Multiplication
Each original claim-premise pair generates **6 training samples**:

1. **2 ADU Identification samples** (claim + premise)
2. **2 ADU Classification samples** (claim + premise)  
3. **1 Stance Classification sample** (claim-premise pair)
4. **1 Relationship Identification sample** (claim-premise pair)

This results in 6x data augmentation from the original dataset.

## Training Architecture Differences

### Encoder Multi-task Training (ModernBERT)

```python
def train_argument_mining_modernbert(train_data, model_name="answerdotai/ModernBERT-base"):
    # Format data for ModernBERT training
    formatted_train_data = format_for_argument_mining_modernbert(train_df)
    formatted_eval_data = format_for_argument_mining_modernbert(eval_df)
    
    task_models = {}
    for task in ["adu_identification", "adu_classification", "stance_classification", "relationship_identification"]:
        # Filter data for specific task
        task_data = [item for item in formatted_train_data if item["task"] == task]
        task_eval_data = [item for item in formatted_eval_data if item["task"] == task]
        
        # Determine num_labels for the current task
        num_labels = TASKS[task]["num_labels"]
        
        # Setup model and tokenizer for this task
        model, tokenizer = setup_modernbert_model(model_name, num_labels=num_labels)
        
        # Train separate model for each task
        trainer = setup_training_modernbert(model, train_dataset, eval_dataset, 
                                          output_dir=f"./argument-mining-modernbert-{task}")
        trainer.train()
        
        # Store model for inference
        task_models[task] = {"model": model, "tokenizer": tokenizer}
```

**Key Characteristics:**
- **4 separate models** trained (one per task)
- **Task-specific classification heads** with different num_labels
- **Binary classification** for all tasks
- **Separate inference** required for each task

### Decoder Unified Training (TinyLlama/Mistral)

```python
def train_argument_mining_model(train_data, model_id=training_params.model_id):
    # Setup single model and tokenizer
    model, tokenizer = setup_model(model_id)
    
    # Format data for training (all tasks combined)
    formatted_train_data = format_for_argument_mining(train_data)
    formatted_eval_data = format_for_argument_mining(eval_data)
    
    # Single dataset with all tasks
    hf_train_dataset = Dataset.from_list(formatted_train_data)
    hf_eval_dataset = Dataset.from_list(formatted_eval_data)
    
    # Single model training
    trainer = setup_training(model, train_dataset, eval_dataset)
    trainer.train()
    
    return model, tokenizer, peft_model_id
```

**Key Characteristics:**
- **Single unified model** handles all tasks
- **Instruction-based differentiation** between tasks
- **Natural language generation** instead of classification
- **Unified inference** with task specification in prompt
