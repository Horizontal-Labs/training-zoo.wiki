This guide covers how to use trained PEFT models for inference and comprehensive evaluation across all argument mining tasks.

## Overview

## Inference Pipeline (ModernBERTArgumentMiner)

### Architecture Overview

The inference pipeline processes text through a **3-stage argument mining workflow**:

1. **ADU Identification** → Find argumentative discourse units in text
2. **ADU Classification** → Classify each ADU as claim or premise  
3. **Stance Analysis** → Determine relationships between claims and premises

### Core Data Structures

```python
@dataclass
class ArgumentUnit:
    """Represents an identified argument unit (ADU)"""
    text: str
    start_pos: int
    end_pos: int
    type: str  # 'claim' or 'premise'
    confidence: float

@dataclass
class StanceRelation:
    """Represents a stance relationship between a claim and premise"""
    claim_text: str
    premise_text: str
    stance: str  # 'pro' or 'con'
    confidence: float

@dataclass
class ArgumentStructure:
    """Complete argument structure for a text"""
    original_text: str
    claims: List[ArgumentUnit]
    premises: List[ArgumentUnit]
    stance_relations: List[StanceRelation]
```

### Pipeline Initialization

```python
# Configuration
BASE_MODEL_PATH = "answerdotai/ModernBERT-base"
ADAPTER_PATHS = {
    'adu_identification': "./path/to/adu_identification_adapter",
    'adu_classification': "./path/to/adu_classification_adapter", 
    'stance_classification': "./path/to/stance_classification_adapter"
}

# Initialize pipeline
miner = ModernBERTArgumentMiner(
    base_model_path=BASE_MODEL_PATH,
    adapter_paths=ADAPTER_PATHS
)
```

### Task-Specific Model Loading

The pipeline uses **lazy loading** - models are loaded only when needed:

```python
def load_model_for_task(self, task_name: str):
    """Load model with specific LoRA adapter for a task"""
    # Load base model based on task type
    if self.task_configs[task_name]['task_type'] == 'token_classification':
        base_model = AutoModelForTokenClassification.from_pretrained(
            self.base_model_path,
            num_labels=len(self.task_configs[task_name]['labels'])
        )
    else:
        base_model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model_path,
            num_labels=len(self.task_configs[task_name]['labels'])
        )
    
    # Load LoRA adapter
    model = PeftModel.from_pretrained(base_model, self.adapter_paths[task_name])
```

### Task Configurations

```python
task_configs = {
    'adu_identification': {
        'labels': ['No', 'Yes'],
        'task_type': 'token_classification'  # Token-level classification
    },
    'adu_classification': {
        'labels': ['claim', 'premise'],
        'task_type': 'sequence_classification'  # Sentence-level classification
    },
    'stance_classification': {
        'labels': ['con', 'pro'],
        'task_type': 'sequence_classification'  # Pair classification
    }
}
```

## Three-Stage Processing Pipeline

### Stage 1: ADU Identification

**Purpose**: Find spans of text that contain argumentative discourse units

```python
def identify_adus(self, text: str, confidence_threshold: float = 0.5) -> List[ArgumentUnit]:
    model = self.load_model_for_task('adu_identification')
    
    # Tokenize with offset mapping for span extraction
    inputs = self.tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512,
        return_offsets_mapping=True  # Critical for span extraction
    ).to(self.device)
    
    # Token-level predictions
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)
        predictions = torch.argmax(logits, dim=-1)
    
    # Convert token predictions to text spans
    pred_labels = [labels[p] for p in predictions[0].cpu().numpy()]
    confidences = probabilities[0, :, 1].cpu().numpy()  # 'Yes' class confidence
```

**Span Extraction Logic**:
```python
# Extract continuous spans of ADU tokens
current_span = None
for i, (pred_label, confidence, offset) in enumerate(zip(pred_labels, confidences, offset_mapping)):
    if pred_label == 'Yes' and confidence > confidence_threshold:
        if current_span is None:
            current_span = {'start': offset[0].item(), 'end': offset[1].item()}
        else:
            current_span['end'] = offset[1].item()  # Extend span
    else:
        if current_span is not None:
            # End current span and create ArgumentUnit
            span_text = text[current_span['start']:current_span['end']].strip()
            adus.append(ArgumentUnit(...))
```

**Sentence-Level Fallback**:
```python
# If no ADUs identified, use sentence segmentation
if not adus and use_sentence_fallback:
    sentences = self.extract_sentences(text)  # Simple regex split
    # Convert each sentence to ArgumentUnit with default confidence
```

### Stage 2: ADU Classification

**Purpose**: Classify each identified ADU as either claim or premise

```python
def classify_adu_type(self, adu_text: str) -> tuple[str, float]:
    model = self.load_model_for_task('adu_classification')
    
    inputs = self.tokenizer(
        adu_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    ).to(self.device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)
        prediction = torch.argmax(outputs.logits, dim=-1)
        confidence = torch.max(probabilities).item()
    
    labels = self.task_configs['adu_classification']['labels']
    return labels[prediction.item()], confidence
```

**Confidence Combination**:
```python
# Update ADU with classification results
adu.type = adu_type
adu.confidence = min(adu.confidence, confidence)  # Take minimum confidence across tasks
```

### Stage 3: Stance Analysis

**Purpose**: Determine stance relationships between all claim-premise pairs

```python
def classify_stance(self, claim_text: str, premise_text: str) -> tuple[str, float]:
    model = self.load_model_for_task('stance_classification')
    
    # Format input with special tokens (match training format)
    combined_text = f"[CLS] {claim_text} [SEP] {premise_text} [SEP]"
    
    inputs = self.tokenizer(combined_text, ...).to(self.device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1)
        prediction = torch.argmax(outputs.logits, dim=-1)
        confidence = torch.max(probabilities).item()
    
    return labels[prediction.item()], confidence
```

**All-Pairs Analysis**:
```python
# Generate stance relations for all claim-premise pairs
for claim in claims:
    for premise in premises:
        stance, confidence = self.classify_stance(claim.text, premise.text)
        stance_relations.append(StanceRelation(...))
```

## JSON Input/Output Interface

### Input Format
```json
{
  "text": "Urban gardening is not just a trend; it is a necessary adaptation to modern urban life. Cities are increasingly crowded, and access to fresh produce is often limited in low-income neighborhoods..."
}
```

### Output Format
```json
{
  "original_text": "Urban gardening is not just a trend...",
  "claims": [
    {
      "text": "Urban gardening is not just a trend; it is a necessary adaptation to modern urban life",
      "start_position": 0,
      "end_position": 87,
      "confidence": 0.8945
    }
  ],
  "premises": [
    {
      "text": "Cities are increasingly crowded, and access to fresh produce is often limited in low-income neighborhoods",
      "start_position": 89,
      "end_position": 194,
      "confidence": 0.7234
    }
  ],
  "stance_relations": [
    {
      "claim": "Urban gardening is not just a trend...",
      "premise": "Cities are increasingly crowded...",
      "stance": "pro",
      "confidence": 0.9123
    }
  ],
  "summary": {
    "total_claims": 1,
    "total_premises": 3,
    "pro_relations": 2,
    "con_relations": 1
  }
}
```

## Evaluation System (ArgumentMiningEvaluator)

### Benchmark Data Preparation

```python
def prepare_benchmark_data(self) -> List[Dict[str, Any]]:
    """Prepare benchmark data for evaluation"""
    # Load quality data from database
    claims, premises_lists, categories_lists = get_quality_data(benchmark_data)
    
    examples = []
    for i, (claim, premises_list, categories_list) in enumerate(zip(claims, premises_lists, categories_lists)):
        for j, (premise, category) in enumerate(zip(premises_list, categories_list)):
            example = {
                'claim_id': claim.id,
                'premise_id': premise.id,
                'claim_text': claim.text,
                'premise_text': premise.text,
                'stance': category,  # stance_pro or stance_con
                'claim_type': 'claim',  # Ground truth for ADU classification
                'premise_type': 'premise',  # Ground truth for ADU classification
            }
            examples.append(example)
```

### Task-Specific Evaluation Methods

#### ADU Classification Evaluation
```python
def predict_adu_classification(self, text: str) -> str:
    model = self.load_model_for_task('adu_classification')
    
    inputs = self.tokenizer(text, ...).to(self.device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=-1)
        
    labels = self.task_configs['adu_classification']['labels']
    return labels[prediction.item()]
```

#### Stance Classification Evaluation
```python
def predict_stance_classification(self, claim_text: str, premise_text: str) -> str:
    model = self.load_model_for_task('stance_classification')
    
    # Must match training format exactly
    combined_text = f"[CLS] {claim_text} [SEP] {premise_text} [SEP]"
    
    inputs = self.tokenizer(combined_text, ...).to(self.device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=-1)
        
    labels = self.task_configs['stance_classification']['labels']
    return labels[prediction.item()]
```

### Comprehensive Evaluation Pipeline

```python
def evaluate_all_tasks(self) -> Dict[str, Any]:
    examples = self.prepare_benchmark_data()
    
    # Initialize storage
    predictions = {
        'adu_classification_claim': [],
        'adu_classification_premise': [], 
        'stance_classification': []
    }
    
    ground_truth = {
        'adu_classification_claim': [],
        'adu_classification_premise': [],
        'stance_classification': []
    }
    
    # Run predictions for all examples
    for example in tqdm(examples):
        # ADU Classification (separate predictions for claims and premises)
        claim_pred = self.predict_adu_classification(example['claim_text'])
        premise_pred = self.predict_adu_classification(example['premise_text'])
        
        predictions['adu_classification_claim'].append(claim_pred)
        predictions['adu_classification_premise'].append(premise_pred)
        
        # Stance Classification
        stance_pred = self.predict_stance_classification(
            example['claim_text'], example['premise_text']
        )
        predictions['stance_classification'].append(stance_pred)
        
        # Ground truth mapping
        stance_gt = 'pro' if example['stance'] == 'stance_pro' else 'con'
        ground_truth['stance_classification'].append(stance_gt)
```

### Metrics Calculation

```python
# Calculate comprehensive metrics for each task
for task_name in predictions.keys():
    y_true = ground_truth[task_name]
    y_pred = predictions[task_name]
    
    # Filter out None values
    filtered = [(yt, yp) for yt, yp in zip(y_true, y_pred) if yt is not None]
    y_true_filtered, y_pred_filtered = zip(*filtered)
    
    results[task_name] = {
        'accuracy': accuracy_score(y_true_filtered, y_pred_filtered),
        'f1_macro': f1_score(y_true_filtered, y_pred_filtered, average='macro'),
        'f1_weighted': f1_score(y_true_filtered, y_pred_filtered, average='weighted'),
        'classification_report': classification_report(y_true_filtered, y_pred_filtered, output_dict=True),
        'confusion_matrix': confusion_matrix(y_true_filtered, y_pred_filtered).tolist(),
        'predictions': list(y_pred_filtered),
        'ground_truth': list(y_true_filtered)
    }
```

### Error Analysis

```python
def create_error_analysis(self) -> pd.DataFrame:
    """Create detailed error analysis for failed predictions"""
    examples = self.prepare_benchmark_data()
    
    error_data = []
    stance_preds = self.results['stance_classification']['predictions']
    stance_gt = self.results['stance_classification']['ground_truth']
    
    for i, (example, pred, gt) in enumerate(zip(examples, stance_preds, stance_gt)):
        if pred != gt:
            error_data.append({
                'claim_id': example['claim_id'],
                'premise_id': example['premise_id'],
                'claim_text': example['claim_text'][:100] + '...',
                'premise_text': example['premise_text'][:100] + '...',
                'predicted': pred,
                'ground_truth': gt,
                'error_type': f"{gt} -> {pred}"
            })
            
    return pd.DataFrame(error_data)
```

## Usage Examples

### Production Inference
```python
# Initialize inference pipeline
miner = ModernBERTArgumentMiner(BASE_MODEL_PATH, ADAPTER_PATHS)

# Process text
example_input = {"text": "Your argumentative text here..."}
json_input = json.dumps(example_input)
result = miner.process_json_input(json_input)

# Result contains structured argument analysis
```

### Model Evaluation
```python
# Initialize evaluator
evaluator = ArgumentMiningEvaluator(BASE_MODEL_PATH, ADAPTER_PATHS)

# Run comprehensive evaluation
results = evaluator.evaluate_all_tasks()

# Print summary
evaluator.print_results_summary()

# Save detailed results
evaluator.save_detailed_results("evaluation_results.json")

# Generate error analysis
error_df = evaluator.create_error_analysis()
error_df.to_csv("error_analysis.csv", index=False)
```

