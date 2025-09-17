A modular training repository for experimenting with Parameter-Efficient Fine-Tuning (PEFT) techniques on transformer models for argument mining tasks. Features implementations across encoder models (RoBERTa, DeBERTa, ModernBERT) and decoder models (TinyLlama, Mistral) using LoRA adapters. Not all training approaches lead to final PEFT adapters (only TinyLlama & ModernBERT).

## Tasks

Our models are trained on four core argument mining tasks:

1. **ADU Identification**: Detecting argumentative discourse units
2. **ADU Classification**: Distinguishing claims from premises  
3. **Stance Classification**: Determining pro/con positions
4. **Relationship Identification**: Finding supportive/contradictory relationships

## Notebooks Overview in this Repository
### Decoder
- [Finetuning_PEFT_Decoder_Mistral.ipynb](https://github.com/Horizontal-Labs/training-zoo/blob/main/decoder/Finetuning_PEFT_Decoder_Mistral.ipynb): PEFT finetuning with Mistral
- [Finetuning_PEFT_Decoder_TinyLlama.ipynb]:(https://github.com/Horizontal-Labs/training-zoo/blob/main/decoder/Finetuning_PEFT_Decoder_TinyLlama.ipynb) PEFT finetuning with TinyLlama
- [Test-inference-finetuned-tinyLLAMA.ipynb](https://github.com/Horizontal-Labs/training-zoo/blob/main/decoder/Test-inference-finetuned-tinyLLAMA.ipynb): Inference testing

### Encoder
- [Finetuning_PEFT_encoder-RoBERTa.ipynb](https://github.com/Horizontal-Labs/training-zoo/blob/main/encoder/Finetuning_PEFT_encoder-RoBERTa.ipynb)
- [Finetuning_PEFT_encoder-modernBERT.ipynb](https://github.com/Horizontal-Labs/training-zoo/blob/main/encoder/Finetuning_PEFT_encoder-modernBERT.ipynb)
- [deberta_benchmark_eval_done.ipynb](https://github.com/Horizontal-Labs/training-zoo/blob/main/encoder/deberta_benchmark_eval_done.ipynb)

## Page Overview of this Wiki
- [Datasets used for Finetuning](https://github.com/Horizontal-Labs/training-zoo/wiki/Fine-Tuning-Datasets)
- [Multitask Architecture Approach](https://github.com/Horizontal-Labs/training-zoo/wiki/Multi%E2%80%90task-Architecture-Approach)
- [PEFT Configuration Guide](https://github.com/Horizontal-Labs/training-zoo/wiki/Parameter%E2%80%90Efficient-Fine%E2%80%90Tuning-(PEFT)-Configuration-Guide)
- [Inference and Evaluation Guide](https://github.com/Horizontal-Labs/training-zoo/wiki/Model-Inference-&-Evaluation-Guide)
- [Glossary](https://github.com/Horizontal-Labs/training-zoo/wiki/Glossary)
