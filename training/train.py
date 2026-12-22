import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd

from windows import make_windows
from model import Net, WINDOW, HORIZON, THRESHOLD

def to_tensor(table):
    return torch.tensor(table.to_numpy(), dtype=torch.float32)


EPOCHS = 1

torch.manual_seed(0)

df = pd.read_csv("training/data/UKLL_30min.csv", parse_dates=["time"])
df = df[df["time"].dt.year >= 2013] # До 2013 найбільше пропусків та решти незручного. Це не аргумент відкидати, але хай буде

X, y, time = make_windows(df, WINDOW, HORIZON)

train = time.dt.year <= 2019
val = time.dt.year == 2020

X_train, y_train = to_tensor(X[train]), to_tensor(y[train])
X_val, y_val = to_tensor(X[val]), to_tensor(y[val])

train_data = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_data, batch_size=256, shuffle=True)
val_data = TensorDataset(X_val, y_val)
val_loader = DataLoader(val_data, batch_size=256)


model = Net(inputs=X_train.shape[1])
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

with torch.no_grad():
    print(torch.sigmoid(model(X_val[:5])))

for epoch in range(EPOCHS):
    model.train()
    for xb, yb in train_loader:
        loss = loss_fn(model(xb).squeeze(1), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            prob = torch.sigmoid(model(xb).squeeze(1))
            pred = prob > THRESHOLD

            tp += ((pred == yb) & (pred == 1)).sum().item() # TODO: Переписати простіше
            fp += ((pred != yb) & (pred == 1)).sum().item()
            fn += ((~pred == yb) & (pred == 0)).sum().item()

        recall = tp / (tp + fn)
        precision = tp / (tp + fp) if tp + fp else 0
        f1 = 2 * tp / (2 * tp + fp + fn)
    
    print(epoch, loss.item())
    print(f'Recall: {recall:.2f}, precision: {precision:.2f}, F1: {f1:.2f}')

torch.save(model.state_dict(), "model.pt")

with torch.no_grad():
    print(torch.sigmoid(model(X_val[:5])))