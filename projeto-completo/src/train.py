"""Loop de treino: CrossEntropyLoss em logits, Muon+AdamW, scheduler WSD, early stopping com restauração dos melhores pesos."""
from dataclasses import dataclass
import copy, os, numpy as np, torch, torch.nn as nn
from .data import loaders
from .model import MLP
from .optim import constroi_otimizador, aplica_lr
from .metrics import metricas, softmax

DEV = os.environ.get('MLP_DEVICE', 'cpu')   # 'cpu' | 'cuda'
torch.set_num_threads(1)   # modelos minúsculos: 1 thread é mais rápido e reprodutível; paralelizamos entre runs


@dataclass
class Cfg:
    hidden: tuple = (128, 128, 64)
    act: str = "relu"
    layernorm: bool = True
    dropout: float = 0.2
    wd: float = 0.01
    lr: float = 1e-3
    batch: int = 128
    epochs: int = 80
    opt: str = "muon"            # 'muon' (Muon+AdamW) | 'adamw'
    muon_primeira: bool = False
    sched: str = "wsd"           # 'wsd' | 'warmcos' | 'const'
    es: bool = True
    patience: int = 15
    class_weight: bool = False   # extra (fora da especificação)
    parar_em: int = 0            # >0: treina só essas épocas (retreino final), mantendo o scheduler de 'epochs'


def logits_de(model, dl):
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in dl:
            out.append(model(xb.to(DEV)).cpu())
    return torch.cat(out).numpy()


def treina(cfg: Cfg, c, seed: int, hist=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dl_tr, dl_av = loaders(c, cfg.batch, seed)
    model = MLP(c.n_in, tuple(cfg.hidden), cfg.act, cfg.layernorm, cfg.dropout).to(DEV)
    mopt = constroi_otimizador(model, cfg.opt, cfg.lr, cfg.wd, cfg.muon_primeira)
    base = [o.param_groups[0]["lr"] for o in mopt.opts]
    w = None
    if cfg.class_weight:
        cont = np.bincount(c.ytr, minlength=3)
        w = torch.tensor(len(c.ytr) / (3 * cont), dtype=torch.float32, device=DEV)
    lossf = nn.CrossEntropyLoss(weight=w)
    total = cfg.epochs * len(dl_tr)
    passo = 0
    melhor = dict(loss=1e9, ep=-1, state=None)
    sem_melhora = 0
    H = []
    n_ep = cfg.parar_em if cfg.parar_em > 0 else cfg.epochs
    for ep in range(n_ep):
        model.train()
        soma = 0.0
        n = 0
        for xb, yb in dl_tr:
            xb, yb = xb.to(DEV), yb.to(DEV)
            aplica_lr(mopt, base, passo, total, cfg.sched)
            passo += 1
            mopt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            mopt.step()
            soma += loss.detach() * len(yb)
            n += len(yb)
        lg = logits_de(model, dl_av)
        p = softmax(lg)
        m = metricas(p, c.yav)
        H.append(dict(ep=ep + 1, loss_tr=float(soma) / n, val_loss=m["logloss"], val_acc=m["acc"], val_f1=m["f1_macro"], lr=mopt.lrs()[0]))
        if m["logloss"] < melhor["loss"] - 1e-5:
            melhor = dict(loss=m["logloss"], ep=ep + 1, state=copy.deepcopy(model.state_dict()))
            sem_melhora = 0
        else:
            sem_melhora += 1
            if cfg.es and sem_melhora >= cfg.patience:
                break
    if cfg.es and melhor["state"] is not None:
        model.load_state_dict(melhor["state"])   # restaura melhores pesos
    lg = logits_de(model, dl_av)
    p = softmax(lg)
    return dict(model=model, probs=p, metr=metricas(p, c.yav, completo=True), hist=H if hist else None,
                melhor_ep=melhor["ep"] if cfg.es else len(H), epocas=len(H))
