# Homework
# Comparing GCN and GAT for Product Category Prediction

Advanced Artificial Intelligence course project. Graph Intelligence module.

## What this project does

This project compares two graph neural network models, GCN and GAT, on a
node classification task. The dataset is the Amazon Photo co-purchase
graph: each node is a product, each edge connects two products that are
often bought together, and the goal is to predict a product's category
using only its neighbours, with just a few labelled examples per category.

Both models use the exact same two-layer setup. The only thing that
changes is how they combine information from neighbours:

- **GCN** gives every neighbour the same weight (a simple average).
- **GAT** learns a weight for each neighbour using attention.

Three experiments were run:

1. **Main comparison**: GCN vs GAT, averaged over 5 random splits.
2. **Depth test**: accuracy with 1, 2, 3, and 4 layers.
3. **Label test**: accuracy with 5, 10, and 20 labelled products per category.

## Files in this repo

| File | What it is |
|---|---|
| `graph_report.docx` | The full written report |
| `graph_gcn_vs_gat.py` | Short script, trains GCN and GAT once each (quick demo) |
| `graph_experiment.py` | Full script, runs all three experiments and saves `results.json` |
| `make_graph_figs.py` | Reads `results.json` and generates the report figures |
| `results.json` | Output from `graph_experiment.py` (the real numbers used in the report) |

## How to run it

```bash
pip install torch torch_geometric scikit-learn matplotlib numpy
```

For a quick check that everything works:
```bash
python graph_gcn_vs_gat.py
```

For the full set of results used in the report:
```bash
python graph_experiment.py
```
This trains 16 model configurations (main comparison + depth test + label
test), each averaged over 5 seeds, so it takes a while, especially GAT on
CPU. It saves everything to `results.json`.

To regenerate the figures from `results.json`:
```bash
python make_graph_figs.py
```

The Amazon Photo dataset downloads automatically the first time any script
is run.

## Main results

| Model | Accuracy | Macro F1 | Parameters |
|---|---|---|---|
| GCN | 67.0% | 0.613 | ~12k |
| GAT | 88.0% | 0.867 | ~97k |

GAT was ahead by a large margin in every experiment. It was also far more
stable: GCN's accuracy swung by more than 20 points depending on the
number of layers, while GAT's results changed smoothly. Full details,
tables, and discussion are in `graph_report.docx`.

## Note on reproducibility

Every result is averaged over 5 random train/test splits and can be
reproduced exactly by running `graph_experiment.py`, since all random
seeds are fixed in the code. Results may still vary slightly by 1-2 points
depending on the PyTorch and PyTorch Geometric versions used.

## Author

[Student Name], supervised by [Supervisor Name]
School of Computer Science and Technology, Harbin Institute of Technology, Shenzhen
Advanced Artificial Intelligence Course, 2026
