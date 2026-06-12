# DGCL

**Learn to Perturb: Degree-Aware Graph Contrastive Learning for Collaborative Filtering**


## Datasets
The three public datasets can be downloaded from [LightCSCF](https://github.com/qingzhuyanyue/LightCSCF)

## Environment

The running environment used in our experiments is:

```bash
python == 3.9.18
pytorch == 1.11.0
cuda == 11.3
scipy == 1.11.3
numpy == 1.26.4
tqdm == 4.66.2
```

## Best Hyper-parameters

The best hyper-parameters for the three datasets are listed below.

### Douban-book

```txt
dataset_path = ./dataset/
dataset = douban-book
top_K = [10, 20]
training_epochs = 500
early_stopping = 50
interval = 1
embedding_size = 256
batch_size = 4096
test_batch_size = 4096
learn_rate = 0.001
K_scm = 10
K_psm = 10
lambda_prior = 1
eps_scm = 0.5
eps_psm = 0.5
reg_lambda = 0.00001
GCN_layer = 2
ssl_lambda = 0.3
temperature = 0.2
sparsity_test = 0
```

### Tmall

```txt
dataset_path = ./dataset/
dataset = tmall
top_K = [10, 20]
training_epochs = 500
early_stopping = 50
interval = 1
embedding_size = 256
batch_size = 4096
test_batch_size = 4096
learn_rate = 0.001
K_scm = 10
K_psm = 10
lambda_prior = 1
eps_scm = 0.5
eps_psm = 0.5
reg_lambda = 0.00001
GCN_layer = 2
ssl_lambda = 0.6
temperature = 0.2
sparsity_test = 0
```

### Amazon-book

```txt
dataset_path = ./dataset/
dataset = amazon-book
top_K = [10, 20]
training_epochs = 500
early_stopping = 50
interval = 1
embedding_size = 256
batch_size = 4096
test_batch_size = 4096
learn_rate = 0.001
K_scm = 5
K_psm = 5
lambda_prior = 1
eps_scm = 1
eps_psm = 1
reg_lambda = 0.00001
GCN_layer = 2
ssl_lambda = 1
temperature = 0.15
sparsity_test = 0
```

## How to Run

1. Configure the dataset and hyper-parameters in `configure/DGCL.txt`.
2. Run DGCL with:

```bash
python main.py --model=DGCL --gpu_id=0
```

You can also run `python main.py` and select `DGCL` from the model list if it is registered in the local ID-GRec entry.


## Acknowledgments
This repository implements DGCL based on the open-source [ID-GRec](https://github.com/BlueGhostYi/ID-GRec) framework.
