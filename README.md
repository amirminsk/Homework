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



[Student Name], supervised by [Supervisor Name]
School of Computer Science and Technology, Harbin Institute of Technology, Shenzhen
Advanced Artificial Intelligence Course, 2026
