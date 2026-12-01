"""MLP: [Linear -> (LayerNorm) -> ativação -> (Dropout)] x L -> Linear(3). Inicialização He."""
import torch, torch.nn as nn

ATIV = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}


class MLP(nn.Module):
    def __init__(self, n_in, hidden=(128, 128, 64), act="relu", layernorm=True, dropout=0.2, n_out=3):
        super().__init__()
        self.hidden_linears = nn.ModuleList()
        camadas, d = [], n_in
        for h in hidden:
            lin = nn.Linear(d, h)
            self.hidden_linears.append(lin)
            camadas += [lin] + ([nn.LayerNorm(h)] if layernorm else []) + [ATIV[act]()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            d = h
        self.body = nn.Sequential(*camadas)
        self.head = nn.Linear(d, n_out)            # logits (CrossEntropyLoss aplica o softmax internamente)
        self.reset()

    def reset(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")   # He (fan_in)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.body(x))
