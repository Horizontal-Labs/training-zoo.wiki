Definitions of technical terms, concepts, and datasets used in this project.

## Argument Mining Concepts
**Argument Discourse Unit (ADU)**: The smallest meaningful component of an argument (e.g., a claim or premise).

**Claim:** A statement asserting a position (e.g., "Taxes should be lowered").

**Premise:** A supporting statement that provides evidence for a claim (e.g., "High taxes discourage innovation").

**Stance:** The position of an argument (pro/con) relative to a topic.


## Models & Techniques
**LM (Language Model):** Model trained to predict the probability of word sequences. Traditional LMs (e.g., n-gram models) are simpler statistical systems, while modern LMs use neural networks (e.g. BERT).

**LLM (Large Language Model):** A type of neural language model with billions of parameters, trained on massive text corpora to perform a wide range of tasks such as text generation, summarization, and reasoning (e.g., GPT-4, LLaMA).

**Transformer:** A neural network architecture using self-attention to process entire text sequences in parallel. Orginally designed as an encoder-decoder architecture (e.g. BART) for machine translation. Variants use encoders only (e.g. BERT) or decoders only (e.g. GPT). 

**Encoder**: In the context of NLP, a neural network component that processes input text and transforms it to a numerical representation (e.g. embedding)

**Decoder**: In the context of NLP, a neutral network component that takes an encoded representation and generates an output sequence (e.g. predicted text as in translations)

**BERT:** An encoder-only transformer-based model that reads text bidirectionally (left-to-right and right-to-left) to understand context.

**GPT:** A decoder-only transformer model that predicts text sequentially (left-to-right) for tasks like text generation.

**Attention Mechanism:** A method for models to focus on specific parts of input text when making predictions.

**Tokenization:** Splitting text into smaller units (tokens) like words or subwords (e.g., "unbelievable" → ["un", "believ", "able"]).

**Embeddings:** Numerical representations of words/tokens that capture their meaning (e.g., similar words have similar vectors).

**Fine-tuning:** Adapting a pre-trained model (e.g., BERT) to a specific task (e.g., claim detection).

**PEFT (Parameter-Efficient Fine-Tuning):** Techniques that adapt large language models to new tasks without retraining all parameters, reducing computation and memory requirements.

**LoRa (LOw-Rank Adaptation):** A PEFT technique for LLMs, not all model weights get updated. It only injects small trainable matrices into certain layers. That reduces memory and computation costs.

**In-context Learning:** Guiding decoder-only models (e.g., GPT) using prompts with examples instead of explicit training (fine-tuning).

**Instruction Learning:** Training approach where a decoder-only language model is fine-tuned or trained to follow explicit instructions provided in the input prompt

**Multitask Approach:** A fine-tuning strategy where a language model is trained simultaneously on multiple different tasks.

**Classification Header:** A task-specific output layer added on top of an encoder-only model (like BERT) designed for classification tasks. Typically consists of a simple neural network layer (e.g., a linear layer) that takes the encoder’s output and maps it to class probabilities. 

**Prompt Engineering:** Designing input prompts to improve model outputs (e.g., clarifying "claim" vs. "premise").

## Evaluation & Metrics
**Precision:** The percentage of correctly identified argument components (e.g., claims) out of all detected components.

**Recall:** The percentage of actual argument components successfully detected by the model.

**F1-Score:** A balanced average of precision and recall.

**Accuracy:** The overall correctness of model predictions.

**Domain Adaptation:** Adjusting models to perform well on data from new domains (e.g., politics → law).


## Challenges & Ethics
**Bias:** Unfair model behaviour due to skewed training data (e.g., favouring majority viewpoints).

**Overfitting:** When a model memorizes training data but fails to generalize to new examples.

**Noisy Text:** Unstructured or informal language (e.g., social media posts) that complicates argument detection.