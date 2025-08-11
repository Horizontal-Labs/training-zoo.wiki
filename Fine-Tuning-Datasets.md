# Datasets

Using real-world data to fine-tune a language model for argument mining ensures it can handle the complexity and variability of human discourse. Debate datasets offer a valuable resource because they present a balanced distribution of pro and con arguments.

The data for this project is derived from a combination of two distinct datasets:

## args.me
The [args.me](https://webis.de/data.html) dataset is a large-scale collection of argumentative texts curated from the args.me search engine, which provides users with balanced pro and con arguments on controversial topics. It contains over 300,000 arguments extracted from the debate portals Debatewise, IDebate.org, Debatepedia, and Debate.org. The data is annotated with stance information (pro / con) and linked to their corresponding topics. The dataset is widely used in argument mining research due to its topic coverage, and structured stance labeling, making it a valuable resource for training and evaluating models in tasks like argument retrieval, stance classification, and argument quality assessment. The data is also accessible via through [ir-datasets.com](https://ir-datasets.com/argsme.html), [Hugging Face](https://huggingface.co/datasets/webis/args_me) or [Zenodo](https://doi.org/10.5281/zenodo.3274635).

[Yamen Ajjour et al.. Data Acquisition for Argument Search: The args.me corpus. In Christoph Benzmüller and Heiner Stuckenschmidt, editors, 42nd German Conference on Artificial Intelligence (KI 2019), pages 48–59, September 2019. Springer.](https://link.springer.com/chapter/10.1007/978-3-030-30179-8_4)

## IBM Dataset
The [IBM Debater® Claim Stance Dataset](https://research.ibm.com/haifa/dept/vst/debating_data.shtml) was created in the context of the IBM Debater Project. It is a benchmark resource developed to support stance classification in argumentative texts and contains annotated sets. It contains 2,394 manually annotated claims across 55 debate topics, each labeled as either supporting (pro) or contesting (con) the given topic. The claims were sourced from Wikipedia and annotated to reflect their stance supported by a semantic framework that considers sentiment and target alignment between claims and topics. 

[Roy Bar-Haim et al. Stance classification of context-dependent claims. Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics: Volume 1, Long Papers. 2017.](https://aclanthology.org/E17-1024.pdf)

## Argument / Data Model in this Project
Our database schema is designed to model argumentative structures found in both datasets. The core of the schema revolves around Argumentative Discourse Units (ADUs), represented in the ADU table, which stores individual argumentative texts along with their type and associated domain. Each ADU belongs to a specific domain (e.g., debate topic or source context), modeled in the Domain table. To capture the relationships between ADUs, such as supporting or attacking, we use the Relationship table, which links a pair of ADUs and categorizes their argumentative relation (e.g., pro/con).

More information and documentation of the database can be found in the [README and Wiki](https://github.com/Horizontal-Labs/Argument-Mining/blob/main/README.md) of the Argument Mining DB Repository.