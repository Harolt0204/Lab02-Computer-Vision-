# ============================================
# IMPORTS
# ============================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# ============================================
# REPRODUCIBILIDAD
# ============================================
torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# ============================================
# DATASET + NORMALIZATION
# ============================================
DATASET_DIR = "C:/Users/Harolt/Desktop/Sem-02-2025/Sem-01-2026/Computational Vision/Computer_Vision/Labs"

transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616))
])

full_train = torchvision.datasets.CIFAR10(
    root=DATASET_DIR, train=True, download=False, transform=transform_train
)

test_set = torchvision.datasets.CIFAR10(
    root=DATASET_DIR, train=False, download=False, transform=transform_test
)

# Split 45k train / 5k val
train_size = 45000
val_size = len(full_train) - train_size
train_set, val_set = random_split(full_train, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_set, batch_size=64, shuffle=False)
test_loader  = DataLoader(test_set, batch_size=64, shuffle=False)

# ============================================
# BASELINE MODEL
# ============================================
class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(16 * 16 * 16, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv(x)))
        x = torch.flatten(x, 1)
        return self.fc(x)

# ============================================
# IMPROVED MODEL
# ============================================
class ImprovedCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        # Global Average Pooling (reduce parameters)
        self.gap = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.gap(x)
        x = torch.flatten(x,1)
        return self.fc(x)

# ============================================
# UTILS
# ============================================
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def evaluate(model, loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for x,y in loader:
            x,y = x.to(device), y.to(device)
            preds = model(x).argmax(1)
            correct += (preds==y).sum().item()
    return correct/len(loader.dataset)

def train_model(model, epochs):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    train_accs = []
    val_accs = []

    for epoch in range(epochs):
        model.train()
        correct = 0

        for x,y in train_loader:
            x,y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out,y)
            loss.backward()
            optimizer.step()

            correct += (out.argmax(1)==y).sum().item()

        train_acc = correct/len(train_set)
        val_acc = evaluate(model,val_loader)

        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch+1}/{epochs} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    return train_accs, val_accs

# ============================================
# TRAIN BOTH MODELS
# ============================================
EPOCHS = 25

print("\n===== BASELINE =====")
baseline = BaselineCNN().to(device)
print("Params:", count_params(baseline))
b_train, b_val = train_model(baseline, EPOCHS)
baseline_test = evaluate(baseline, test_loader)

print("\n===== IMPROVED =====")
improved = ImprovedCNN().to(device)
print("Params:", count_params(improved))
i_train, i_val = train_model(improved, EPOCHS)
improved_test = evaluate(improved, test_loader)

# ============================================
# RESULTS
# ============================================
print("\n===== RESULTS =====")
print(f"Baseline Test Accuracy: {baseline_test*100:.2f}%")
print(f"Improved Test Accuracy: {improved_test*100:.2f}%")
print(f"Improvement: {(improved_test-baseline_test)*100:.2f}%")

# ============================================
# PLOT CURVES (Train vs Val por modelo)
# ============================================
epochs_range = range(1, EPOCHS + 1)

plt.figure(figsize=(12,5))

# --- Baseline ---
plt.subplot(1,2,1)
plt.plot(epochs_range, [x*100 for x in b_train], label="Train")
plt.plot(epochs_range, [x*100 for x in b_val], label="Validation")
plt.title("Baseline CNN")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

# --- Improved ---
plt.subplot(1,2,2)
plt.plot(epochs_range, [x*100 for x in i_train], label="Train")
plt.plot(epochs_range, [x*100 for x in i_val], label="Validation")
plt.title("Improved CNN")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()