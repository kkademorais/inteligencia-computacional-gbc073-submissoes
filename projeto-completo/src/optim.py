"""Otimizadores (Muon nas lineares ocultas + AdamW no resto) e scheduler Warmup-Stable-Decay (decay em cosseno)."""
import math, torch
import torch.optim._muon as _muon


def _ns_fp32(grad, ns_coefficients, ns_steps, eps):
    """Newton-Schulz (mesmo algoritmo do torch.optim.Muon) em float32.
    A versão nativa usa bfloat16, muito lenta em CPU sem suporte nativo (~25x); em float32 o resultado é equivalente."""
    a, b, c = ns_coefficients
    X = grad.to(dtype=torch.float32, copy=True)
    if X.size(0) > X.size(1):
        X = X.T
    X = X / X.norm().clamp(min=eps)
    for _ in range(ns_steps):
        A = X @ X.T
        B = torch.addmm(A, A, A, beta=b, alpha=c)
        X = torch.addmm(X, B, X, beta=a)
    if grad.size(0) > grad.size(1):
        X = X.T
    return X


_muon._zeropower_via_newtonschulz = _ns_fp32


class MultiOpt:
    """Agrupa vários otimizadores atrás da interface step/zero_grad e aplica o scheduler a todos."""
    def __init__(self, opts):
        self.opts = opts

    def zero_grad(self):
        for o in self.opts:
            o.zero_grad(set_to_none=True)

    def step(self):
        for o in self.opts:
            o.step()

    def lrs(self):
        return [o.param_groups[0]["lr"] for o in self.opts]


def constroi_otimizador(model, modo="muon", lr=1e-3, wd=0.01, muon_primeira=False):
    """modo='muon'  : Muon nas Linear ocultas (matrizes 2D oculta->oculta; opcionalmente também a de entrada);
                      AdamW na camada de entrada (se muon_primeira=False), na saída (head), biases e LayerNorm.
       modo='adamw' : AdamW em todos os parâmetros (controle)."""
    if modo == "adamw":
        return MultiOpt([torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)])
    ids_muon = [id(l.weight) for i, l in enumerate(model.hidden_linears) if i > 0 or muon_primeira]
    p_muon = [p for p in model.parameters() if id(p) in ids_muon]
    p_adam = [p for p in model.parameters() if id(p) not in ids_muon]
    # adjust_lr_fn='match_rms_adamw' escala o passo do Muon para o mesmo RMS do AdamW -> mesmo lr nos dois
    muon = torch.optim.Muon(p_muon, lr=lr, weight_decay=wd, momentum=0.95, nesterov=True, adjust_lr_fn="match_rms_adamw")
    adam = torch.optim.AdamW(p_adam, lr=lr, weight_decay=wd)
    return MultiOpt([muon, adam]) if p_muon else MultiOpt([adam])


def fator_lr(passo, total, tipo="wsd", warm=0.05, decay=0.30, piso=0.01):
    """Multiplicador do lr.
       wsd     : warmup linear (warm) -> platô -> decaimento em COSSENO nos últimos 'decay' passos.
       warmcos : warmup linear -> cosseno até o fim.   const: 1."""
    if tipo == "const":
        return 1.0
    w = max(1, int(warm * total))
    if passo < w:
        return (passo + 1) / w
    ini = w if tipo == "warmcos" else int((1 - decay) * total)
    if passo < ini:
        return 1.0
    prog = min(1.0, (passo - ini) / max(1, total - ini))
    return piso + (1 - piso) * 0.5 * (1 + math.cos(math.pi * prog))


def aplica_lr(mopt, base_lrs, passo, total, tipo):
    f = fator_lr(passo, total, tipo)
    for o, b in zip(mopt.opts, base_lrs):
        for g in o.param_groups:
            g["lr"] = b * f
