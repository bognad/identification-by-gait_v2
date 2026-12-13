import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EMBEDDING_DIM, FEATURE_DIM, HIDDEN_DIM, LSTM_LAYERS


class GaitLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = HIDDEN_DIM,
        emb_dim: int = EMBEDDING_DIM,
        num_layers: int = LSTM_LAYERS,
        num_classes: int | None = None,
        bidirectional: bool = False,
        pooling: str = "mean",
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.pooling = pooling
        fc_in = hidden_dim * (2 if pooling == "meanstd" else 1)
        self.fc_emb = nn.Linear(fc_in, emb_dim)
        self.num_classes = num_classes
        self.fc_cls = nn.Linear(emb_dim, num_classes) if num_classes is not None else None

    def forward(self, x: torch.Tensor):
        out, (h_n, c_n) = self.lstm(x)
        if self.pooling == "last":
            pooled = h_n[-1]
        elif self.pooling == "meanstd":
            pooled = torch.cat([out.mean(dim=1), out.std(dim=1)], dim=1)
        else:
            pooled = out.mean(dim=1)
        emb = F.normalize(self.fc_emb(pooled), p=2, dim=1)
        logits = self.fc_cls(emb) if self.fc_cls is not None else None
        return emb, logits


def load_gait_model(path, device: str = "cpu", pooling: str = "mean") -> GaitLSTM:
    model = GaitLSTM(input_dim=FEATURE_DIM, hidden_dim=HIDDEN_DIM, emb_dim=EMBEDDING_DIM,
                     num_layers=LSTM_LAYERS, num_classes=None, pooling=pooling)
    state = torch.load(str(path), map_location="cpu")
    state = {k: v for k, v in state.items() if not k.startswith("fc_cls.")}
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model
