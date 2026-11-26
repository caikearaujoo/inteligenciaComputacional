"""
melhorias.py - Experimentos do Desafio 4 (trabalho final)
Disciplina: Inteligencia Computacional
Autores: Caike e Izidro

Quatro perguntas, todas respondidas SO com treino e validacao (o teste nem
vira tensor aqui; ele e medido uma unica vez, no final, pelo modelo.py):

  sanidade     A rede esta mesmo aprendendo?
               (a) perda antes de treinar x ln(7), que e a perda do chute uniforme;
               (b) rotulos embaralhados: sem relacao entre entrada e rotulo, a rede
                   NAO deveria passar da classe majoritaria;
               (c) decorar 256 exemplos: a rede e o otimizador conseguem chegar a
                   ~100% num conjunto minusculo (se nem isso, ha bug).
  referencias  Com o que comparar os nossos numeros? Classe majoritaria, modelo
               linear, KNN, Arvore de Decisao e Random Forest.
  capacidade   A rede e pequena demais? Mesma receita do Desafio 3 (Muon + AdamW,
               warmup + cosseno, 40 epocas), mudando so o tamanho das camadas.
  pesos        Dar mais peso na perda as classes raras ajuda o F1 macro?

Uso:
    py -u melhorias.py sanidade referencias
    py -u melhorias.py capacidade
    py -u melhorias.py pesos            (usa a melhor capacidade, ou --camadas 512,256)
"""

import contextlib
import csv
import io
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

from modelo import (EPOCAS, FRACAO_WARMUP, PESO_DECAY, TAMANHO_LOTE, TAXA_ADAMW, MLP,
                    criar_otimizadores, usar_muon_float32)
from preprocessamento import NOMES_CLASSES, executar_pipeline

usar_muon_float32()   # Newton-Schulz em float32: mesma conta, ~75x mais rapido em CPU

ARQUIVO_RESULTADOS = "resultados_melhorias.csv"
PASTA_HISTORICOS = "historicos_melhorias"
N_CLASSES = 7
ASPEN = NOMES_CLASSES.index("Aspen")


# ---------------------------------------------------------------------------
# dados (so treino e validacao)
# ---------------------------------------------------------------------------
def carregar():
    with contextlib.redirect_stdout(io.StringIO()):
        X_tr, X_va, _X_te, y_tr, y_va, _y_te, _ = executar_pipeline()
    return (torch.tensor(X_tr.to_numpy()), torch.tensor(y_tr),
            torch.tensor(X_va.to_numpy()), torch.tensor(y_va))


def metricas(y_real, predito):
    return dict(
        f1_macro=f1_score(y_real, predito, average="macro", zero_division=0),
        acuracia=accuracy_score(y_real, predito),
        balanceada=balanced_accuracy_score(y_real, predito),
        recall_aspen=recall_score(y_real, predito, labels=[ASPEN], average="macro",
                                  zero_division=0),
    )


def salvar_linha(linha):
    with open(ARQUIVO_RESULTADOS, "a", newline="", encoding="utf-8") as arq:
        escritor = csv.DictWriter(arq, fieldnames=list(linha.keys()))
        if arq.tell() == 0:
            escritor.writeheader()
        escritor.writerow(linha)


# ---------------------------------------------------------------------------
# treino com a receita do Desafio 3 (a mesma do modelo.py), com historico
# ---------------------------------------------------------------------------
def treinar_receita(modelo, X_tr, y_tr, X_va, y_va, epocas=EPOCAS, semente=0,
                    peso_classes=None, nome_historico=None):
    """
    Muon (matrizes ocultas) + AdamW (vieses e saida), warmup 5% + cosseno.
    A cada epoca mede a validacao inteira e uma amostra fixa de 87 mil
    exemplos do TREINO (do mesmo tamanho da validacao). Comparar as duas
    mostra se a rede esta decorando: treino subindo e validacao parada = overfitting.
    Devolve as metricas da melhor epoca pelo F1 macro da validacao.
    """
    if len(modelo.camadas) > 1:
        otimizadores = criar_otimizadores(modelo)
    else:   # modelo linear: nao ha matriz oculta para o Muon, tudo vai pro AdamW
        otimizadores = [torch.optim.AdamW(modelo.parameters(), lr=TAXA_ADAMW,
                                          weight_decay=PESO_DECAY)]
    total = epocas * math.ceil(len(X_tr) / TAMANHO_LOTE)
    aquec = max(1, int(FRACAO_WARMUP * total))

    def fator(passo):
        if passo < aquec:
            return (passo + 1) / aquec
        return 0.5 * (1.0 + math.cos(math.pi * (passo - aquec) / (total - aquec)))

    agendas = [torch.optim.lr_scheduler.LambdaLR(o, fator) for o in otimizadores]
    gerador = torch.Generator().manual_seed(semente)
    amostra_tr = torch.randperm(len(X_tr), generator=torch.Generator().manual_seed(123))[:len(X_va)]
    y_va_np, y_am_np = y_va.numpy(), y_tr[amostra_tr].numpy()

    historico, melhor = [], None
    for epoca in range(1, epocas + 1):
        modelo.train()
        soma, n = 0.0, 0
        for idx in torch.randperm(len(X_tr), generator=gerador).split(TAMANHO_LOTE):
            for o in otimizadores:
                o.zero_grad()
            perda = F.cross_entropy(modelo(X_tr[idx]), y_tr[idx], weight=peso_classes)
            perda.backward()
            for o in otimizadores:
                o.step()
            for a in agendas:
                a.step()
            soma += perda.item() * len(idx)
            n += len(idx)

        modelo.eval()
        with torch.no_grad():
            logits_va = modelo(X_va)
            perda_va = F.cross_entropy(logits_va, y_va).item()
            pred_va = logits_va.argmax(1).numpy()
            pred_am = modelo(X_tr[amostra_tr]).argmax(1).numpy()
        m_va = metricas(y_va_np, pred_va)
        m_tr = metricas(y_am_np, pred_am)
        historico.append(dict(epoca=epoca, perda_treino=round(soma / n, 5),
                              perda_validacao=round(perda_va, 5),
                              f1_treino=round(m_tr["f1_macro"], 5),
                              f1_validacao=round(m_va["f1_macro"], 5),
                              acc_treino=round(m_tr["acuracia"], 5),
                              acc_validacao=round(m_va["acuracia"], 5)))
        if melhor is None or m_va["f1_macro"] > melhor["f1_macro"]:
            melhor = dict(m_va, melhor_epoca=epoca, f1_treino=m_tr["f1_macro"],
                          acc_treino=m_tr["acuracia"], perda_validacao=perda_va)

    if nome_historico:
        os.makedirs(PASTA_HISTORICOS, exist_ok=True)
        caminho = os.path.join(PASTA_HISTORICOS, nome_historico + ".csv")
        with open(caminho, "w", newline="", encoding="utf-8") as arq:
            escritor = csv.DictWriter(arq, fieldnames=list(historico[0].keys()))
            escritor.writeheader()
            escritor.writerows(historico)
    return melhor


def rodar_rede(experimento, config, camadas, semente, dados, peso_classes=None):
    X_tr, y_tr, X_va, y_va = dados
    torch.manual_seed(semente)
    modelo = MLP(X_tr.shape[1], N_CLASSES, camadas_ocultas=camadas)
    n_param = sum(p.numel() for p in modelo.parameters())
    inicio = time.time()
    m = treinar_receita(modelo, X_tr, y_tr, X_va, y_va, semente=semente,
                        peso_classes=peso_classes,
                        nome_historico=f"{experimento}_{config}_s{semente}".replace(" ", ""))
    linha = dict(experimento=experimento, config=config, semente=semente, parametros=n_param,
                 exemplos_por_parametro=round(len(X_tr) / n_param, 1),
                 f1_macro=round(m["f1_macro"], 4), acuracia=round(m["acuracia"], 4),
                 balanceada=round(m["balanceada"], 4), recall_aspen=round(m["recall_aspen"], 4),
                 f1_treino=round(m["f1_treino"], 4), acc_treino=round(m["acc_treino"], 4),
                 melhor_epoca=m["melhor_epoca"], segundos=round(time.time() - inicio, 1))
    salvar_linha(linha)
    print(f"  [{experimento}] {config:<22} s{semente} | {n_param:>7} param | "
          f"F1 val {linha['f1_macro']:.4f} (treino {linha['f1_treino']:.4f}) | "
          f"acc {linha['acuracia']:.4f} | Aspen {linha['recall_aspen']:.3f} | "
          f"ep {linha['melhor_epoca']:2d} | {linha['segundos']:.0f}s", flush=True)
    return linha


def resumo(experimento):
    grupos = defaultdict(list)
    with open(ARQUIVO_RESULTADOS, encoding="utf-8") as arq:
        for r in csv.DictReader(arq):
            if r["experimento"] == experimento:
                grupos[r["config"]].append(r)
    print(f"\n=== {experimento}: media +- desvio entre sementes (validacao) ===")
    linhas = []
    for config, rs in grupos.items():
        col = lambda k: np.array([float(r[k]) for r in rs])
        linhas.append((col("f1_macro").mean(), config, rs, col))
    for media, config, rs, col in sorted(linhas, key=lambda x: -x[0]):
        print(f"  {config:<22} n={len(rs)} | F1 {media:.4f} +-{col('f1_macro').std():.4f} | "
              f"acc {col('acuracia').mean():.4f} | Aspen {col('recall_aspen').mean():.3f} | "
              f"F1 treino {col('f1_treino').mean():.4f}", flush=True)
    return {config: media for media, config, _, _ in linhas}


# ---------------------------------------------------------------------------
# 1. sanidade
# ---------------------------------------------------------------------------
def experimento_sanidade(dados):
    X_tr, y_tr, X_va, y_va = dados
    resultado = {}
    print("\n##### SANIDADE #####", flush=True)

    # (a) perda antes de treinar
    torch.manual_seed(0)
    modelo = MLP(X_tr.shape[1], N_CLASSES)
    with torch.no_grad():
        logits = modelo(X_tr)
        perda0 = F.cross_entropy(logits, y_tr).item()
        desvio_logits = logits.std().item()
        acerto0 = (logits.argmax(1) == y_tr).float().mean().item()
    resultado["perda_inicial"] = perda0
    resultado["ln7"] = math.log(7)
    resultado["desvio_logits_inicial"] = desvio_logits
    resultado["acuracia_inicial"] = acerto0
    print(f"(a) perda antes de treinar: {perda0:.4f} | ln(7) = {math.log(7):.4f} | "
          f"desvio dos logits {desvio_logits:.3f} | acuracia {acerto0:.4f}", flush=True)

    # (b) rotulos embaralhados (o treino embaralhado; a validacao continua real)
    y_falso = y_tr[torch.randperm(len(y_tr), generator=torch.Generator().manual_seed(7))]
    torch.manual_seed(0)
    modelo = MLP(X_tr.shape[1], N_CLASSES)
    m = treinar_receita(modelo, X_tr, y_falso, X_va, y_va, epocas=5, semente=0,
                        nome_historico="sanidade_rotulos_embaralhados")
    resultado["embaralhado"] = m
    print(f"(b) rotulos embaralhados (5 epocas): acc val {m['acuracia']:.4f} | "
          f"F1 val {m['f1_macro']:.4f} | majoritaria {np.bincount(y_va.numpy()).max() / len(y_va):.4f}",
          flush=True)

    # (c) decorar 256 exemplos
    torch.manual_seed(0)
    modelo = MLP(X_tr.shape[1], N_CLASSES)
    idx = torch.randperm(len(X_tr), generator=torch.Generator().manual_seed(1))[:256]
    Xp, yp = X_tr[idx], y_tr[idx]
    otim = torch.optim.Adam(modelo.parameters(), lr=1e-2)
    curva = []
    for passo in range(1, 1001):
        otim.zero_grad()
        perda = F.cross_entropy(modelo(Xp), yp)
        perda.backward()
        otim.step()
        if passo in (1, 10, 50, 100, 250, 500, 1000):
            with torch.no_grad():
                acc = (modelo(Xp).argmax(1) == yp).float().mean().item()
            curva.append((passo, perda.item(), acc))
            print(f"(c) decorar 256 exemplos: passo {passo:4d} | perda {perda.item():.4f} | "
                  f"acuracia nesses 256 {acc:.4f}", flush=True)
    resultado["decorar_256"] = curva

    with open("sanidade.json", "w", encoding="utf-8") as arq:
        json.dump(resultado, arq, indent=2, default=float)


# ---------------------------------------------------------------------------
# 2. referencias
# ---------------------------------------------------------------------------
def experimento_referencias(dados):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier

    X_tr, y_tr, X_va, y_va = (t.numpy() for t in dados)
    print("\n##### REFERENCIAS #####", flush=True)

    def registrar(config, predito, segundos, extra=""):
        m = metricas(y_va, predito)
        linha = dict(experimento="referencias", config=config, semente=0, parametros="",
                     exemplos_por_parametro="", f1_macro=round(m["f1_macro"], 4),
                     acuracia=round(m["acuracia"], 4), balanceada=round(m["balanceada"], 4),
                     recall_aspen=round(m["recall_aspen"], 4), f1_treino="", acc_treino="",
                     melhor_epoca="", segundos=round(segundos, 1))
        salvar_linha(linha)
        print(f"  {config:<28} F1 {m['f1_macro']:.4f} | acc {m['acuracia']:.4f} | "
              f"bal {m['balanceada']:.4f} | Aspen {m['recall_aspen']:.3f} | {segundos:.0f}s {extra}",
              flush=True)

    # classe majoritaria
    registrar("majoritaria", np.full_like(y_va, np.bincount(y_tr).argmax()), 0)

    # linear: a nossa MLP sem camada oculta, mesma receita (Muon nao tem matriz oculta
    # aqui, entao tudo vai pro AdamW)
    t = time.time()
    torch.manual_seed(0)
    modelo = MLP(X_tr.shape[1], N_CLASSES, camadas_ocultas=())
    m = treinar_receita(modelo, *dados, semente=0)
    linha = dict(experimento="referencias", config="linear (softmax)", semente=0,
                 parametros=sum(p.numel() for p in modelo.parameters()), exemplos_por_parametro="",
                 f1_macro=round(m["f1_macro"], 4), acuracia=round(m["acuracia"], 4),
                 balanceada=round(m["balanceada"], 4), recall_aspen=round(m["recall_aspen"], 4),
                 f1_treino=round(m["f1_treino"], 4), acc_treino=round(m["acc_treino"], 4),
                 melhor_epoca=m["melhor_epoca"], segundos=round(time.time() - t, 1))
    salvar_linha(linha)
    print(f"  {'linear (softmax)':<28} F1 {m['f1_macro']:.4f} | acc {m['acuracia']:.4f} | "
          f"Aspen {m['recall_aspen']:.3f} | {time.time() - t:.0f}s", flush=True)

    # arvore de decisao: profundidade escolhida pela validacao
    for prof in (10, 20, None):
        t = time.time()
        arvore = DecisionTreeClassifier(max_depth=prof, random_state=0).fit(X_tr, y_tr)
        registrar(f"arvore (prof {prof or 'livre'})", arvore.predict(X_va), time.time() - t,
                  f"| folhas {arvore.get_n_leaves()}")

    # random forest: 100 arvores livres, cada uma num sorteio com reposicao do treino
    t = time.time()
    floresta = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0).fit(X_tr, y_tr)
    registrar("random forest (100)", floresta.predict(X_va), time.time() - t)

    # KNN: calcula os 15 vizinhos uma vez e vota com k = 1, 3, 5, 15
    t = time.time()
    knn = KNeighborsClassifier(n_neighbors=15, n_jobs=-1).fit(X_tr, y_tr)
    _, vizinhos = knn.kneighbors(X_va)
    rotulos = y_tr[vizinhos]
    segundos = time.time() - t
    for k in (1, 3, 5, 15):
        votos = np.apply_along_axis(lambda r: np.bincount(r, minlength=N_CLASSES), 1, rotulos[:, :k])
        registrar(f"knn (k={k})", votos.argmax(1), segundos)


# ---------------------------------------------------------------------------
# 3. capacidade
# ---------------------------------------------------------------------------
CAPACIDADES = {
    "128-64 (atual)": (128, 64),
    "256-128": (256, 128),
    "512-256": (512, 256),
    "1024-512": (1024, 512),
    "512-512-256": (512, 512, 256),
}


def experimento_capacidade(dados, sementes=(0, 1, 2)):
    """Triagem com 1 semente; as 2 melhores e a atual ganham mais 2 sementes."""
    print("\n##### CAPACIDADE (triagem, semente 0) #####", flush=True)
    for config, camadas in CAPACIDADES.items():
        rodar_rede("capacidade", config, camadas, 0, dados)
    medias = resumo("capacidade")
    escolhidas = sorted(medias, key=lambda c: -medias[c])[:2]
    if "128-64 (atual)" not in escolhidas:
        escolhidas.append("128-64 (atual)")
    print(f"\n##### CAPACIDADE (confirmacao: {', '.join(escolhidas)}) #####", flush=True)
    for config in escolhidas:
        for s in sementes[1:]:
            rodar_rede("capacidade", config, CAPACIDADES[config], s, dados)
    return resumo("capacidade")


# ---------------------------------------------------------------------------
# 4. pesos por classe
# ---------------------------------------------------------------------------
def experimento_pesos(dados, camadas, sementes=(0, 1, 2), so_variantes=None):
    """
    F.cross_entropy(weight=w) multiplica a perda de cada exemplo pelo peso da
    classe dele. 'balanceado' = N / (7 * n_c): errar uma Cottonwood (rara) passa
    a custar ~100x mais que errar uma Lodgepole (comum). 'raiz' e a versao
    suave (raiz quadrada do balanceado). Os pesos sao normalizados para media 1.
    """
    _, y_tr, _, _ = dados
    contagem = torch.bincount(y_tr, minlength=N_CLASSES).float()
    balanceado = len(y_tr) / (N_CLASSES * contagem)
    variantes = {"sem pesos": None,
                 "raiz": balanceado.sqrt() / balanceado.sqrt().mean(),
                 "balanceado": balanceado / balanceado.mean()}
    nome_camadas = "-".join(map(str, camadas))
    print(f"\n##### PESOS POR CLASSE (rede {nome_camadas}) #####", flush=True)
    for nome, w in variantes.items():
        if w is not None:
            print(f"  pesos {nome}: " + ", ".join(f"{c} {v:.2f}" for c, v in zip(NOMES_CLASSES, w)))
    for nome, w in variantes.items():
        if so_variantes and nome not in so_variantes:
            continue
        for s in sementes:
            rodar_rede("pesos", f"{nome} [{nome_camadas}]", camadas, s, dados, peso_classes=w)
    resumo("pesos")


if __name__ == "__main__":
    pedidos = sys.argv[1:]
    camadas_pesos = None
    if "--camadas" in pedidos:
        i = pedidos.index("--camadas")
        camadas_pesos = tuple(int(c) for c in pedidos[i + 1].split(","))
        pedidos = pedidos[:i] + pedidos[i + 2:]
    # --sementes 0  e  --variantes raiz,balanceado  (para rodar so um pedaco)
    sementes_pesos, variantes_pesos = (0, 1, 2), None
    if "--sementes" in pedidos:
        i = pedidos.index("--sementes")
        sementes_pesos = tuple(int(s) for s in pedidos[i + 1].split(","))
        pedidos = pedidos[:i] + pedidos[i + 2:]
    if "--variantes" in pedidos:
        i = pedidos.index("--variantes")
        variantes_pesos = pedidos[i + 1].split(",")
        pedidos = pedidos[:i] + pedidos[i + 2:]

    dados = carregar()
    if "sanidade" in pedidos:
        experimento_sanidade(dados)
    if "referencias" in pedidos:
        experimento_referencias(dados)
    medias = None
    if "capacidade" in pedidos:
        medias = experimento_capacidade(dados)
    if "pesos" in pedidos:
        if camadas_pesos is None:
            medias = medias or resumo("capacidade")
            camadas_pesos = CAPACIDADES[max(medias, key=medias.get)]
        experimento_pesos(dados, camadas_pesos, sementes_pesos, variantes_pesos)
