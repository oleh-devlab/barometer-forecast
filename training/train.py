import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import HORIZON, THRESHOLD, WINDOW, Net
from windows import make_windows

EPOCHS = 15
BATCH_SIZE = 256
LEARNING_RATE = 0.001


def to_tensor(table):
    return torch.tensor(table.to_numpy(), dtype=torch.float32)


torch.manual_seed(0)

# ------- Дані

df = pd.read_csv("training/data/goerlitz_tenths.csv", parse_dates=["time"])
df = df[df["time"].dt.year >= 2013]  # До 2013 найбільше пропусків та решти незручного. Це не аргумент відкидати, але хай буде

X, y, time = make_windows(df, WINDOW, HORIZON)

is_train = time.dt.year <= 2021
is_val = time.dt.year.isin([2022, 2023])

X_train, y_train = to_tensor(X[is_train]), to_tensor(y[is_train])
X_val, y_val = to_tensor(X[is_val]), to_tensor(y[is_val])

train_data = TensorDataset(X_train, y_train)
val_data = TensorDataset(X_val, y_val)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

print(f"В середньому дощу у навчальних: {y_train.mean().item():.2f}, \nу перевірці: {y_val.mean().item():.2f}")

# ------- Модель

model = Net(inputs=X.shape[1])
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ------- Навчання

for epoch in range(EPOCHS):
    model.train()
    train_total = 0

    for xb, yb in train_loader:
        loss = loss_fn(model(xb).squeeze(1), yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_total += loss.item()

    model.eval()
    val_total = 0
    tp = fp = fn = 0

    with torch.no_grad():
        for xb, yb in val_loader:
            output = model(xb).squeeze(1)
            val_total += loss_fn(output, yb).item()

            predicted = torch.sigmoid(output) > THRESHOLD
            actual = yb == 1

            tp += (predicted & actual).sum().item()
            fp += (predicted & ~actual).sum().item()
            fn += (~predicted & actual).sum().item()

    train_loss = train_total / len(train_loader)
    val_loss = val_total / len(val_loader)

    recall = tp / (tp + fn)
    precision = tp / (tp + fp) if tp + fp else 0
    f1 = 2 * tp / (2 * tp + fp + fn)

    print(
        f"{epoch + 1:2}  "
        f"похибка: навчання {train_loss:.4f}, 2020 {val_loss:.4f}  |  "
        f"recall {recall:.2f}, precision {precision:.2f}, F1 {f1:.3f}"
    )

torch.save(model.state_dict(), "model.pt")