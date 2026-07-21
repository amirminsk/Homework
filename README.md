# Homework
# Comparing GCN and GAT for Product Category Prediction

Advanced Artificial Intelligence course project. Graph Intelligence module.

## What this project does

This project compares two graph neural network models, GCN and GAT, on a
node classification task. The dataset is the Amazon Photo co-purchase
graph: each node is a product, each edge connects two products that are
often bought together, and the goal is to predict a product's category
using only its neighbours, with just a few labelled examples per category.



## Files in this repo

| File | What it is |
|---|---|
| `graph_experiment.py` | Full script, runs all three experiments and saves `results.json` |
| `results.json` | Output from `graph_experiment.py` (the real numbers used in the report) |


