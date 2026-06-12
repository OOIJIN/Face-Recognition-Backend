    import json
    from pathlib import Path

    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from tqdm import tqdm

    from pathlib import Path

    # Absolute path to this script
    SCRIPT_DIR = Path(__file__).resolve().parent

    # Go up 3 levels to reach project root: FYP/
    PROJECT_ROOT = SCRIPT_DIR.parents[3]

    # =========================
    # CONFIG
    # =========================
    EMB_FILE = PROJECT_ROOT /"FYP/data/outputs/casia_embeddings.npz"
    MAP_FILE = PROJECT_ROOT /"FYP/data/outputs/casia_label_map.json"
    OUT_HEAD = PROJECT_ROOT /"FYP/data/outputs/arcface_head.pth"

    BATCH_SIZE = 512
    EPOCHS = 10
    LR = 1e-3
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ArcFace head params
    MARGIN_M = 0.5
    SCALE_S = 64.0

    # =========================
    class EmbDataset(Dataset):
        def __init__(self, X, y):
            self.X = torch.tensor(X, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.long)

        def __len__(self):
            return self.X.shape[0]

        def __getitem__(self, idx):
            return self.X[idx], self.y[idx]

    class ArcMarginProduct(nn.Module):
        """
        ArcFace margin head.
        Input: normalized embedding (B, 512)
        Output: logits (B, num_classes)
        """
        def __init__(self, in_features, out_features, s=64.0, m=0.5):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(out_features, in_features))
            nn.init.xavier_uniform_(self.weight)

            self.s = s
            self.m = m
            self.cos_m = np.cos(m)
            self.sin_m = np.sin(m)
            self.th = np.cos(np.pi - m)
            self.mm = np.sin(np.pi - m) * m

        def forward(self, x, labels):
            # normalize
            x = nn.functional.normalize(x, dim=1)
            W = nn.functional.normalize(self.weight, dim=1)

            cosine = torch.matmul(x, W.t()).clamp(-1.0, 1.0)
            sine = torch.sqrt(1.0 - torch.pow(cosine, 2))

            phi = cosine * self.cos_m - sine * self.sin_m
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

            one_hot = torch.zeros_like(cosine)
            one_hot.scatter_(1, labels.view(-1, 1), 1.0)

            logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
            logits *= self.s
            return logits

    def main():
        assert EMB_FILE.exists(), f"Missing {EMB_FILE}"
        assert MAP_FILE.exists(), f"Missing {MAP_FILE}"

        data = np.load(EMB_FILE)
        X = data["embeddings"]
        y_raw = data["labels"].tolist()

        with open(MAP_FILE, "r") as f:
            maps = json.load(f)

        label_to_index = maps["label_to_index"]
        y = np.array([label_to_index[str(l)] for l in y_raw], dtype=np.int64)

        num_classes = len(label_to_index)
        in_dim = X.shape[1]

        ds = EmbDataset(X, y)
        dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

        head = ArcMarginProduct(in_features=in_dim, out_features=num_classes, s=SCALE_S, m=MARGIN_M).to(DEVICE)
        opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=1e-4)
        ce = nn.CrossEntropyLoss()

        head.train()
        for epoch in range(1, EPOCHS + 1):
            total_loss = 0.0
            correct = 0
            total = 0

            for xb, yb in tqdm(dl, desc=f"Epoch {epoch}/{EPOCHS}"):
                xb = xb.to(DEVICE, non_blocking=True)
                yb = yb.to(DEVICE, non_blocking=True)

                opt.zero_grad()
                logits = head(xb, yb)
                loss = ce(logits, yb)
                loss.backward()
                opt.step()

                total_loss += loss.item() * xb.size(0)
                pred = logits.argmax(dim=1)
                correct += (pred == yb).sum().item()
                total += xb.size(0)

            avg_loss = total_loss / total
            acc = correct / total
            print(f"Epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.4f}")

        torch.save({"state_dict": head.state_dict()}, OUT_HEAD)
        print(f"✅ Saved head weights to: {OUT_HEAD}")

    if __name__ == "__main__":
        main()
