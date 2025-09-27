from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm.auto import tqdm
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
import nlpaug.augmenter.word as naw

# Datasetini yükleme
df = pd.read_csv("cec_citation_single_cite_202509170922.csv")

data_augmentation = naw.ContextualWordEmbsAug(
    model_path="dbmdz/bert-base-turkish-cased",
    action="substitute",
    device="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
    top_k=5,
)

# Labellı ve label'sız verileri ayırma
df_labeled = df[df["citation_intent"].notna() & (df["citation_intent"] != "")]
df_unlabeled = df[~df.index.isin(df_labeled.index)]  # for semi-supervised later

# Atıfların label'leri
labels = ["background", "basis", "support", "other", "discuss", "differ"]
# Label'leri id'lere dönüştürme (Modele vermek için)
label2id = {l: i for i, l in enumerate(labels)}
# Id'leri label'lere dönüştürme (Modelden çıktı alırken)
id2label = {i: l for l, i in label2id.items()}
# Görselleştirme için sınıf adları
class_names = labels  


# Label'leri encode etme (Modelin anlayabileceği formatta)
y = df_labeled["citation_intent"].map(label2id).astype("int64").values

# Veriyi 80/20 olarak ayırma (stratified)
train_df, test_df, y_train, y_test = train_test_split(
    df_labeled, y, test_size=0.2, random_state=42, stratify=y)

# Veri artırma (data augmentation) - sadece train_df üzerinde
try:
    minority_classes = {"support", "differ", "discuss", "basis", "other"}

    aug_device = "cuda" if torch.cuda.is_available() else "cpu"
    aug = naw.ContextualWordEmbsAug(
        model_path="dbmdz/bert-base-turkish-cased",
        action="substitute",
        device=aug_device,
        top_k=5,
        stopwords=["<CITE>"]
    )

    def augment_text(text: str) -> str:
        return aug.augment(text)
    
    augmented_rows = []
    if len(minority_classes) > 0:
        for _, row in train_df.iterrows():
            label = str(row["citation_intent"]) if pd.notna(row["citation_intent"]) else None
            if label in minority_classes:
                new_text = augment_text(str(row["citation_context"]))
                augmented_rows.append({
                    "citation_context": new_text,
                    "citation_intent": label,
                })
    if augmented_rows:
        train_df = pd.concat([train_df, pd.DataFrame(augmented_rows)], ignore_index=True)
        y_train = train_df["citation_intent"].map(label2id).astype("int64").values
except Exception as e:
    print(f"Augmentation skipped due to error: {e}")

# Tokenizer'ı yükleme
tokenizer = AutoTokenizer.from_pretrained("dbmdz/bert-base-turkish-cased")
SPECIAL_TOKEN = {"additional_special_tokens": ["<CITE>"]}
tokenizer.add_special_tokens(SPECIAL_TOKEN)

# citation_context column'undan textleri alma
train_texts = train_df["citation_context"].astype(str).tolist()
test_texts  = test_df["citation_context"].astype(str).tolist()

# Tokenize etme işlemi
train_enc = tokenizer(
    train_texts,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt"
)
test_enc = tokenizer(
    test_texts,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt"
)

# BERTurk modelini yükleme
model = AutoModelForSequenceClassification.from_pretrained(
    "dbmdz/bert-base-turkish-cased", 
    num_labels=len(labels),
    label2id=label2id,
    id2label=id2label,
    classifier_dropout=0.2
    )
model.resize_token_embeddings(len(tokenizer))
 
# Cihaz seçimi ve modeli cihaza taşıma
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")
model.to(device)

# Dataset class'ı oluşturma
class CitationDataset(Dataset):
    def __init__(self, enc, y):
        self.enc = enc
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.enc.items()} 
        item["labels"] = self.y[idx]
        return item

# Focal Loss class'ı oluşturma
class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=1, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.register_buffer("alpha", alpha if alpha is not None else None)

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=-1)              
        probs = log_probs.exp()
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1) 
        focal_weight = (1 - pt).pow(self.gamma)

        ce = F.nll_loss(log_probs, targets, weight=self.alpha, reduction="none") 
        loss = focal_weight * ce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

# Datasetleri oluşturma
train_dataset = CitationDataset(train_enc, y_train)
test_dataset = CitationDataset(test_enc, y_test)

# DataLoader'ı oluşturma
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Class weightlerini focal loss için oluşturma
num_classes = len(labels)
counts = np.bincount(y_train, minlength=num_classes)
class_weights = counts.sum() / (counts + 1e-6)
class_weights = class_weights ** 0.5 
class_weights = class_weights / class_weights.sum()
class_weights = torch.tensor(class_weights, dtype=torch.float, device=device)

# Optimizer'ı oluşturma
optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.07)

num_epochs = 13
train_steps = len(train_loader) * num_epochs
warmup_steps = int(0.1 * train_steps)
scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, train_steps)
focal = FocalLoss(alpha=class_weights, gamma=1)

os.makedirs("models", exist_ok=True)

# Training işlemi
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    total_train = 0
    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels").to(device)
        logits = model(**batch).logits
        loss = focal(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        running_loss += loss.item()
        preds = logits.argmax(-1)
        running_acc += (preds == labels).sum().item()
        total_train += labels.size(0)

    avg_train_loss = running_loss / max(1, len(train_loader))
    avg_train_acc = running_acc / max(1, total_train)
    print(f"Epoch {epoch+1}/{num_epochs} - train_loss: {avg_train_loss:.4f} - train_acc: {avg_train_acc:.4f}")

# Eğitim bittiğinde modeli kaydet
torch.save(model.state_dict(), "models/best_model.pt")

# En iyi modeli yükleyip test setinde değerlendirme
try:
    model.load_state_dict(torch.load("models/best_model.pt", map_location=device))
    model.to(device)
except Exception as e:
    print(f"Best model could not be loaded: {e}")

model.eval()
test_running_loss = 0.0
test_correct = 0
test_total = 0
test_all_preds = []
test_all_labels = []
with torch.no_grad():
    for batch in test_loader:
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        loss = focal(logits, labels)
        preds = logits.argmax(-1)
        test_running_loss += loss.item()
        test_correct += (preds == labels).sum().item()
        test_total += labels.size(0)
        test_all_preds.extend(preds.detach().cpu().tolist())
        test_all_labels.extend(labels.detach().cpu().tolist())

avg_test_loss = test_running_loss / max(1, len(test_loader))
test_acc = test_correct / test_total if test_total > 0 else 0.0
print(f"Test - loss: {avg_test_loss:.4f} - acc: {test_acc:.4f}")

# Test confusion matrix
try:
    cm_test = confusion_matrix(test_all_labels, test_all_preds, labels=list(range(len(class_names))))
    # Save visual confusion matrices for test
    os.makedirs("reports", exist_ok=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_test, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Test Confusion Matrix")
    plt.tight_layout(); plt.savefig("reports/confusion_matrix_test.png", dpi=200); plt.close()
    with np.errstate(invalid='ignore', divide='ignore'):
        row_sums = cm_test.sum(axis=1, keepdims=True)
        cm_test_norm = np.divide(cm_test, row_sums, out=np.zeros_like(cm_test, dtype=float), where=row_sums!=0)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_test_norm, annot=True, fmt=".2f", cmap="Greens", xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=1)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Test Confusion Matrix (Normalized)")
    plt.tight_layout(); plt.savefig("reports/confusion_matrix_test_norm.png", dpi=200); plt.close()
except Exception as e:
    print(f"Could not compute test confusion matrix: {e}")

# En iyi modeli kalıcı olarak kaydet
model.save_pretrained("models/berturk_intent_best")
tokenizer.save_pretrained("models/berturk_intent_best")