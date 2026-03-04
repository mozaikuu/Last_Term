# =============================================================================
# Voice-Based Speaker Recognition — GPU Accelerated (PyTorch)
# =============================================================================
# Requirements:
#   uv add librosa numpy scikit-learn matplotlib pygad
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
#
# Dataset: LibriSpeech dev-clean
#   Download: https://www.openslr.org/resources/12/dev-clean.tar.gz
# =============================================================================

import os
import pickle
import urllib.request

import numpy as np
import librosa
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import pygad
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder


# =============================================================================
# STEP 1 — Download & Extract Dataset
# =============================================================================

TAR_FILE = "dev-clean.tar.gz"
DATASET_PATH = "LibriSpeech/dev-clean"

if not os.path.exists(TAR_FILE):
    print("Downloading dev-clean.tar.gz ...")
    urllib.request.urlretrieve(
        "https://www.openslr.org/resources/12/dev-clean.tar.gz",
        TAR_FILE
    )
    print("Download complete.")
else:
    print("Archive already downloaded, skipping.")

if not os.path.exists(DATASET_PATH):
    print("Extracting archive ...")
    import tarfile
    with tarfile.open(TAR_FILE, "r:gz") as tar:
        tar.extractall()
    print("Extraction complete.")
else:
    print("Dataset already extracted, skipping.")


# =============================================================================
# STEP 2 — Preprocessing (MFCC extraction)
# =============================================================================

PREPROCESSED_FILE = "preprocessed_data.pkl"
MAX_LEN = 200   # time steps
N_MFCC  = 13   # MFCC coefficients


def preprocess_audio(file_path, sr=16000, n_mfcc=N_MFCC):
    audio, _ = librosa.load(file_path, sr=sr)
    audio = audio / np.max(np.abs(audio))       # normalize
    audio, _ = librosa.effects.trim(audio)      # remove silence
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    return mfccs.T                              # (time, features)


def pad_mfcc(mfcc, max_len=MAX_LEN):
    if mfcc.shape[0] < max_len:
        pad_width = max_len - mfcc.shape[0]
        mfcc = np.pad(mfcc, ((0, pad_width), (0, 0)), mode="constant")
    else:
        mfcc = mfcc[:max_len, :]
    return mfcc


if not os.path.exists(PREPROCESSED_FILE):
    print("Preprocessing audio files ...")
    X, y = [], []

    for speaker in os.listdir(DATASET_PATH):
        speaker_path = os.path.join(DATASET_PATH, speaker)
        if not os.path.isdir(speaker_path):
            continue
        for root, dirs, files in os.walk(speaker_path):
            for file in files:
                if file.endswith(".flac"):
                    fp = os.path.join(root, file)
                    mfccs = preprocess_audio(fp)
                    X.append(pad_mfcc(mfccs))
                    y.append(speaker)

    X = np.array(X)   # (N, 200, 13)
    y = np.array(y)

    print(f"Total samples: {len(X)},  Shape: {X.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    with open(PREPROCESSED_FILE, "wb") as f:
        pickle.dump((X_train, X_test, y_train, y_test), f)
    print("Preprocessed data saved.")
else:
    print("Loading preprocessed data ...")
    with open(PREPROCESSED_FILE, "rb") as f:
        X_train, X_test, y_train, y_test = pickle.load(f)
    print(f"Loaded — Train: {len(X_train)}, Test: {len(X_test)}")


# Flatten for sklearn models
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat  = X_test.reshape(X_test.shape[0],  -1)
print(f"Flattened train shape: {X_train_flat.shape}")


# =============================================================================
# STEP 3 — Baseline: Random Forest (CPU, sklearn)
# =============================================================================

print("\n--- Baseline: Random Forest ---")
rf_baseline = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
rf_baseline.fit(X_train_flat, y_train)
y_pred_rf = rf_baseline.predict(X_test_flat)
acc_rf = accuracy_score(y_test, y_pred_rf)
print(f"Random Forest Accuracy: {acc_rf:.4f}")


# =============================================================================
# STEP 4 — Genetic Algorithm Feature Selection (PyGAD)
# =============================================================================

print("\n--- Genetic Algorithm Feature Selection ---")

def fitness_func(ga_instance, solution, solution_idx):
    selected = np.where(solution == 1)[0]
    if len(selected) == 0:
        return 0.0
    X_tr = X_train[:, :, selected].reshape(X_train.shape[0], -1)
    X_te = X_test[:,  :, selected].reshape(X_test.shape[0],  -1)
    model = RandomForestClassifier(n_estimators=20, n_jobs=-1, random_state=42)
    model.fit(X_tr, y_train)
    return accuracy_score(y_test, model.predict(X_te))

ga = pygad.GA(
    num_generations=8,
    num_parents_mating=4,
    fitness_func=fitness_func,
    sol_per_pop=6,
    num_genes=N_MFCC,
    gene_type=int,
    gene_space=[0, 1],
)
ga.run()

best_mask, best_fitness, _ = ga.best_solution()
print(f"Best Feature Mask : {best_mask}")
print(f"Best GA Accuracy  : {best_fitness:.4f}")
print(f"Selected Features : {np.sum(best_mask)}/{N_MFCC}")


# =============================================================================
# STEP 5 — Voting Classifier (RF + SVM, CPU sklearn)
# =============================================================================

print("\n--- Voting Classifier (RF + SVM) ---")
rf_vote  = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
svm_vote = SVC(probability=True, random_state=42)

voting = VotingClassifier(
    estimators=[("rf", rf_vote), ("svm", svm_vote)],
    voting="soft",
    n_jobs=-1,
)
voting.fit(X_train_flat, y_train)
acc_voting = accuracy_score(y_test, voting.predict(X_test_flat))
print(f"Voting Classifier Accuracy: {acc_voting:.4f}")


# =============================================================================
# STEP 6 — Stacking Classifier with HistGradientBoosting (faster, CPU)
# =============================================================================

print("\n--- Stacking Classifier (RF + SVM + HistGB) ---")
from sklearn.ensemble import StackingClassifier

rf_stack  = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
svm_stack = SVC(probability=True, random_state=42)
gb_stack  = HistGradientBoostingClassifier(max_iter=100, random_state=42)  # fast GPU-friendly GB

stack = StackingClassifier(
    estimators=[("rf", rf_stack), ("svm", svm_stack), ("gb", gb_stack)],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=3,
    n_jobs=-1,
)
stack.fit(X_train_flat, y_train)
acc_stack = accuracy_score(y_test, stack.predict(X_test_flat))
print(f"Stacking Classifier Accuracy: {acc_stack:.4f}")


# =============================================================================
# STEP 7 — GPU Neural Network (PyTorch MLP)
# =============================================================================

print("\n--- PyTorch MLP (GPU if available) ---")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Encode labels
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc  = le.transform(y_test)
num_classes = len(le.classes_)

# Tensors → GPU
X_tr_t = torch.tensor(X_train_flat.astype(np.float32)).to(device)
y_tr_t = torch.tensor(y_train_enc).long().to(device)
X_te_t = torch.tensor(X_test_flat.astype(np.float32)).to(device)
y_te_t = torch.tensor(y_test_enc).long().to(device)

train_loader = DataLoader(
    TensorDataset(X_tr_t, y_tr_t),
    batch_size=64,
    shuffle=True,
)


class SpeakerMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


model     = SpeakerMLP(input_dim=X_train_flat.shape[1], num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

EPOCHS = 30
train_losses = []

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    scheduler.step()
    avg_loss = total_loss / len(train_loader)
    train_losses.append(avg_loss)
    if (epoch + 1) % 5 == 0:
        print(f"  Epoch {epoch+1:3d}/{EPOCHS}  Loss: {avg_loss:.4f}")

# Evaluation
model.eval()
with torch.no_grad():
    preds_gpu = model(X_te_t).argmax(dim=1).cpu().numpy()

acc_mlp = accuracy_score(y_test_enc, preds_gpu)
print(f"MLP (GPU) Accuracy: {acc_mlp:.4f}")


# =============================================================================
# STEP 8 — Plot training loss
# =============================================================================

plt.figure(figsize=(8, 4))
plt.plot(range(1, EPOCHS + 1), train_losses, marker="o", markersize=3)
plt.title("MLP Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.tight_layout()
plt.savefig("training_loss.png", dpi=150)
plt.show()
print("Loss plot saved to training_loss.png")


# =============================================================================
# STEP 9 — Save best model
# =============================================================================

torch.save(model.state_dict(), "speaker_mlp.pth")
print("Model saved to speaker_mlp.pth")


# =============================================================================
# SUMMARY
# =============================================================================

print("\n" + "=" * 50)
print("RESULTS SUMMARY")
print("=" * 50)
print(f"Random Forest (baseline) : {acc_rf:.4f}")
print(f"Voting  (RF + SVM)       : {acc_voting:.4f}")
print(f"Stacking (RF+SVM+HistGB) : {acc_stack:.4f}")
print(f"MLP on {str(device).upper():<4}           : {acc_mlp:.4f}")
print("=" * 50)
