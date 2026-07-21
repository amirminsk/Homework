import json
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Amazon
from torch_geometric.nn import GCNConv, GATConv
from sklearn.metrics import f1_score


hidden_size = 16
num_epochs = 200
learning_rate = 0.01
num_heads = 8
num_seeds = 5     

device = "cuda" if torch.cuda.is_available() else "cpu"



dataset = Amazon(root="data/AmazonPhoto", name="Photo")
data = dataset[0].to(device)
num_classes = dataset.num_classes
num_features = dataset.num_features

print("number of products:", data.num_nodes)
print("number of bought-together links:", data.num_edges)
print("number of categories:", num_classes)


def make_split(labels_per_class, seed):

    torch.manual_seed(seed)
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    for category in range(num_classes):
        product_ids = (data.y == category).nonzero(as_tuple=True)[0]
        product_ids = product_ids[torch.randperm(len(product_ids))]
        chosen = product_ids[:labels_per_class]
        train_mask[chosen] = True
    test_mask = ~train_mask
    return train_mask, test_mask



class GCN(torch.nn.Module):
    def __init__(self, num_layers=2):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        if num_layers == 1:
            self.layers.append(GCNConv(num_features, num_classes))
        else:
            self.layers.append(GCNConv(num_features, hidden_size))
            for _ in range(num_layers - 2):
                self.layers.append(GCNConv(hidden_size, hidden_size))
            self.layers.append(GCNConv(hidden_size, num_classes))

    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x


class GAT(torch.nn.Module):
    def __init__(self, num_layers=2):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        if num_layers == 1:
            self.layers.append(GATConv(num_features, num_classes, heads=1))
        else:
            self.layers.append(GATConv(num_features, hidden_size, heads=num_heads))
            for _ in range(num_layers - 2):
                self.layers.append(GATConv(hidden_size * num_heads, hidden_size, heads=num_heads))
            self.layers.append(GATConv(hidden_size * num_heads, num_classes, heads=1))

    def forward(self, x, edge_index):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if i < len(self.layers) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=0.5, training=self.training)
        return x



def train_and_test(model, train_mask, test_mask):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)

    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()

    model.eval()
    out = model(data.x, data.edge_index)
    predictions = out.argmax(dim=1)

    correct = (predictions[test_mask] == data.y[test_mask]).sum()
    accuracy = int(correct) / int(test_mask.sum())
    f1 = f1_score(data.y[test_mask].cpu(), predictions[test_mask].cpu(), average="macro")
    num_params = sum(p.numel() for p in model.parameters())
    return accuracy, f1, num_params



def run_several_times(model_name, num_layers=2, labels_per_class=20):
    accuracies = []
    f1_scores = []
    params = 0
    for seed in range(num_seeds):
        train_mask, test_mask = make_split(labels_per_class, seed)
        if model_name == "GCN":
            model = GCN(num_layers)
        else:
            model = GAT(num_layers)
        acc, f1, params = train_and_test(model, train_mask, test_mask)
        accuracies.append(acc)
        f1_scores.append(f1)
    avg_acc = sum(accuracies) / len(accuracies)
    avg_f1 = sum(f1_scores) / len(f1_scores)
    return avg_acc, avg_f1, params



print("\n===== MAIN COMPARISON =====")
results = {"main": {}, "depth": {}, "labels": {}}

for model_name in ["GCN", "GAT"]:
    acc, f1, params = run_several_times(model_name)
    results["main"][model_name] = {"accuracy": acc, "f1": f1, "params": params}
    print(f"{model_name}: accuracy={acc:.3f}  f1={f1:.3f}  params={params}")



print("\n===== DEPTH TEST =====")
for num_layers in [1, 2, 3, 4]:
    for model_name in ["GCN", "GAT"]:
        acc, f1, params = run_several_times(model_name, num_layers=num_layers)
        results["depth"].setdefault(model_name, {})[num_layers] = acc
        print(f"layers={num_layers}  {model_name}: accuracy={acc:.3f}")



print("\n===== LABEL AMOUNT TEST =====")
for labels_per_class in [5, 10, 20]:
    for model_name in ["GCN", "GAT"]:
        acc, f1, params = run_several_times(model_name, labels_per_class=labels_per_class)
        results["labels"].setdefault(model_name, {})[labels_per_class] = acc
        print(f"labels_per_class={labels_per_class}  {model_name}: accuracy={acc:.3f}")



with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved results to results.json")