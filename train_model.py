# ============================================
# train_model.py (Optimized + Research Level)
# ============================================

import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from tqdm import tqdm
import pickle
import os
import random

# ============================================
# 1. FIX SEEDS (REPRODUCIBILITY)
# ============================================

def fix_seeds(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

fix_seeds()

print("\n🔹 Loading dataset...")
df = pd.read_csv("dataset_clean.csv")
print(f"Total reviews: {len(df)}")

# ============================================
# 2. AUTO-DETECT COLUMNS
# ============================================

text_col = next((c for c in ["review","text","comment","content"] if c in df.columns), None)
label_col = next((c for c in ["label","deceptive","is_fake","target"] if c in df.columns), None)

if text_col is None or label_col is None:
    raise ValueError("❌ Cannot find text/label column. Check CSV columns!")

texts = df[text_col].fillna("").astype(str).tolist()

# Label mapping
y_raw = df[label_col]
y = y_raw.map(lambda v: 1 if str(v).lower() in ["fake","deceptive","1","spam"] else 0).values

print(f"Fake: {sum(y==1)}, Genuine: {sum(y==0)}")


# ============================================
# 3. LOAD ROBERTA
# ============================================

MODEL_NAME = "roberta-base"
print(f"\n🔹 Loading model: {MODEL_NAME}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()


# ============================================
# 4. EMBEDDING CACHE (SPEED BOOST)
# ============================================

if os.path.exists("embeddings.npy") and os.path.exists("labels.npy"):
    print("\n⚡ Loading cached embeddings...")
    X = np.load("embeddings.npy")
    y = np.load("labels.npy")
else:
    print("\n🔹 Generating RoBERTa embeddings...")

    batch_size = 16
    all_embs = []

    def get_batch_embeddings(batch_texts):
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt"
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            out = model(**inputs).last_hidden_state  # shape: (B, L, 768)

        # MEAN + MAX pooling → much stronger than CLS
        mean_pool = out.mean(dim=1)
        max_pool, _ = out.max(dim=1)
        final = torch.cat([mean_pool, max_pool], dim=1)  # 768 + 768 = 1536

        return final.cpu().numpy()

    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i:i+batch_size]
        batch_emb = get_batch_embeddings(batch)
        all_embs.append(batch_emb)

    X = np.vstack(all_embs)

    np.save("embeddings.npy", X)
    np.save("labels.npy", y)

print("\nEmbedding shape:", X.shape)   # should be (N, 1536)


# ============================================
# 5. TRAIN / TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# ============================================
# 6. RANDOM FOREST (TUNED)
# ============================================

print("\n🔹 Training Random Forest...")

rf = RandomForestClassifier(
    n_estimators=600,
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)

rf.fit(X_train, y_train)

# ============================================
# 7. EVALUATION
# ============================================

y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:,1]

acc = accuracy_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_prob)

print(f"\n🎯 FINAL ACCURACY: {acc*100:.2f}%")
print(f"🔥 ROC-AUC: {roc*100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))


# ============================================
# 8. SAVE MODEL
# ============================================

with open("fake_review_model.pkl", "wb") as f:
    pickle.dump(rf, f)

print("\n✅ Model saved → fake_review_model.pkl")
print("Ready for Streamlit!")
