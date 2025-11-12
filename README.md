

[![Arxiv](https://img.shields.io/badge/Arxiv-2511.07505-blue)](https://arxiv.org/abs/2511.07505)


# FedRW: Efficient Privacy-Preserving Data Reweighting for Enhancing Federated Learning of Language Models

## 📌 Introduction

We propose Federated ReWeighting (FedRW) [[Paper](https://neurips.cc/virtual/2025/loc/san-diego/poster/117040)], the first privacy-preserving framework, to the best of our knowledge, that performs soft deduplication via sample reweighting instead of deletion in federated LLM training, without assuming a trusted third party. At its core, FedRW proposes a secure, frequency-aware reweighting protocol through secure multi-party computation, coupled with a parallel orchestration strategy to ensure efficiency and scalability. During training, FedRW utilizes an adaptive reweighting mechanism with global sample frequencies to adjust individual loss contributions, effectively improving generalization and robustness. 


Empirical results demonstrate that FedRW outperforms the state-of-the-art method by achieving up to 28.78× speedup in preprocessing and approximately 11.42% improvement in perplexity, while offering enhanced security guarantees. FedRW thus establishes a new paradigm for managing duplication in federated LLM training.

This repository contains the source code for the adaptive reweighting mechanism utilized in federated training and perplexity evaluations of fine-tuned language models.


## 🛠️ Instruction

1. Create the environment using conda: `conda env create -f environment.yml`.
2. Activate the environment: `conda activate fedrw`.
3. Configure the `config.py` with the desired parameters.
4. Run `train.py` and `eval.py` for training or evaluation.

## ⚙️ Configuration

Please modify the training configuration in `config.py` according to the following parameters:

| Parameter | Description |
| :--- | :--- | 
| `MODEL_NAME` | Name or path of the language model to be fine-tuned |
| `DATASET` | Name or path of the dataset used for training |
| `BATCH_SIZE` | Number of samples processed in each forward/backward pass |
| `GRADIENT_ACCUMULATION_STEPS` | Number of steps over which gradients are accumulated before an optimizer update |
| `LEARNING_RATE` | Initial learning rate for the AdamW optimizer |
| `DUPLICATE_RATE` | Percentage of duplicate samples to add to the train set (0.0 to 1.0) |
| `MAX_SEQ_LEN` | Maximum sequence length for tokenized input data |
| `CLIENTS` |Number of clients in the federated learning setup (data is split evenly among clients) |
| `ROUNDS` | Number of communication rounds in the FedAvg algorithm |
| `EPOCHS` | Number of local training epochs per communication round |
| `TEST_RATIO` | Ratios of the dataset reserved for testing |
| `SEED` | Random seed for reproducibility |


## 📄 License
This project is licensed under the [MIT license](LICENSE). Please see the LICENSE file for details.


## :pencil2: Citation

If you find this work helpful for your research, please consider giving this repo a star ⭐ and citing our paper:

```bibtex
@misc{ye2025fedrwefficientprivacypreservingdata,
      title={FedRW: Efficient Privacy-Preserving Data Reweighting for Enhancing Federated Learning of Language Models}, 
      author={Pukang Ye and Junwei Luo and Xiaolei Dong and Yunbo Yang},
      year={2025},
      eprint={2511.07505},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2511.07505}, 
}
```

We are thankful to [EP-MPD](https://github.com/vdasu/deduplication) for releasing their code as open-source contributions.

