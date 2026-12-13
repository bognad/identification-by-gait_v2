import sys, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.gait_model import GaitLSTM
from core.config import MODELS_DIR, DATA_DIR

torch.manual_seed(42); random.seed(42); np.random.seed(42)
tr = np.load(DATA_DIR/"gait_sequences_54_train.npz", allow_pickle=True)
va = np.load(DATA_DIR/"gait_sequences_54_val.npz", allow_pickle=True)
tr_seqs = [np.asarray(s, dtype=np.float32) for s in tr['sequences']]
tr_labels = [str(x) for x in tr['labels']]
va_seqs = [np.asarray(s, dtype=np.float32) for s in va['sequences']]
va_labels = [str(x) for x in va['labels']]

def pad_batch(seqs):
    m = max(len(s) for s in seqs)
    out = np.zeros((len(seqs), m, 54), dtype=np.float32)
    for i,s in enumerate(seqs): out[i,:len(s)] = s
    return torch.from_numpy(out)

def embed(model, seqs):
    model.eval()
    with torch.no_grad():
        return model(pad_batch(seqs))[0].numpy()

by_label = {}
for i,l in enumerate(tr_labels): by_label.setdefault(l, []).append(i)
labels = sorted(by_label)

def sample_triplets(n=2):
    a,p,ng = [],[],[]
    for i,l in enumerate(tr_labels):
        for _ in range(n):
            pos = random.choice([j for j in by_label[l] if j != i])
            neg_label = random.choice([x for x in labels if x != l])
            neg = random.choice(by_label[neg_label])
            a.append(tr_seqs[i]); p.append(tr_seqs[pos]); ng.append(tr_seqs[neg])
    return a,p,ng

model = GaitLSTM(input_dim=54, hidden_dim=128, emb_dim=128, num_layers=2, num_classes=None, pooling="mean")
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

def evaluate():
    te = embed(model, tr_seqs); ve = embed(model, va_seqs)
    for k in [1,3,5]:
        ok=0
        for i,e in enumerate(ve):
            sims=te@e; order=np.argsort(-sims)[:k]; top=[tr_labels[j] for j in order]
            ok += va_labels[i] in top
        print(" top",k, ok/len(ve))
    return None

for epoch in range(1, 201):
    model.train(); opt.zero_grad()
    a,p,n = sample_triplets(2)
    ea = model(pad_batch(a))[0]; ep = model(pad_batch(p))[0]; en = model(pad_batch(n))[0]
    loss = F.triplet_margin_loss(ea, ep, en, margin=0.3)
    loss.backward(); opt.step()
    if epoch % 20 == 0:
        print("epoch", epoch, "loss", float(loss.item()))
        evaluate()
torch.save(model.state_dict(), MODELS_DIR/"gait_lstm_18.pth")
print("saved")
