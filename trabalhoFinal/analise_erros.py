"""
analise_erros.py - de onde vem o F1 do modelo final (Desafio 4)

Carrega o modelo_final.pt (57 -> 512 -> 512 -> 256 -> 7, salvo pelo modelo.py) e,
no TESTE, mostra:
  1. a matriz de confusao em contagens e as maiores confusoes (quem vira quem);
  2. exemplos reais: acertos confiantes, erros confiantes e um caso em duvida,
     com os valores ORIGINAIS do terreno (antes da padronizacao);
  3. a mesma matriz para a rede do Desafio 3 (128-64, retreinada com a semente 0)
     para mostrar ONDE a rede maior melhorou.

O teste ja foi olhado uma vez pelo modelo.py e nada aqui escolhe configuracao:
e so descricao do modelo que ja esta fechado.

    py -u analise_erros.py        (salva analise_erros.json)
"""

import json

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

from modelo import (CAMADAS_DESAFIO3, CAMADAS_OCULTAS, MLP, treinar,
                    usar_muon_float32)
from preprocessamento import NOMES_CLASSES, executar_pipeline

COLUNAS_MOSTRAR = ["Elevation", "Slope", "Horizontal_Distance_To_Hydrology",
                   "Horizontal_Distance_To_Roadways"]


def probabilidades(modelo, X):
    modelo.eval()
    with torch.no_grad():
        return torch.softmax(modelo(X), dim=1).numpy()


def maiores_confusoes(matriz, n=6):
    pares = []
    for i in range(len(matriz)):
        for j in range(len(matriz)):
            if i != j and matriz[i, j] > 0:
                pares.append((int(matriz[i, j]), NOMES_CLASSES[i], NOMES_CLASSES[j],
                              round(matriz[i, j] / matriz[i].sum(), 4)))
    return sorted(pares, reverse=True)[:n]


def descrever(i, X_orig, y, prob):
    linha = X_orig.iloc[i]
    solo = [c for c in X_orig.columns if c.startswith("Soil_Type") and linha[c] == 1]
    top = np.argsort(prob[i])[::-1][:3]
    return {
        "real": NOMES_CLASSES[y[i]],
        "predito": NOMES_CLASSES[top[0]],
        "top3": [(NOMES_CLASSES[k], round(float(prob[i][k]), 3)) for k in top],
        "terreno": {c: round(float(linha[c]), 1) for c in COLUNAS_MOSTRAR},
        "solo": solo[0] if solo else None,
    }


def main():
    usar_muon_float32()
    X_tr, X_va, X_te, y_tr, y_va, y_te, scaler = executar_pipeline()

    # valores originais (desfaz a padronizacao so das colunas continuas)
    X_te_orig = X_te.copy()
    cols = list(scaler.feature_names_in_)
    X_te_orig[cols] = scaler.inverse_transform(X_te[cols])

    t = lambda df: torch.tensor(df.to_numpy(), dtype=torch.float32)
    X_tr_t, X_va_t, X_te_t = t(X_tr), t(X_va), t(X_te)
    y_tr_t, y_va_t = torch.tensor(y_tr), torch.tensor(y_va)

    final = MLP(X_te_t.shape[1], len(NOMES_CLASSES), camadas_ocultas=CAMADAS_OCULTAS)
    final.load_state_dict(torch.load("modelo_final.pt"))
    prob = probabilidades(final, X_te_t)
    pred = prob.argmax(1)
    matriz = confusion_matrix(y_te, pred)

    print("\n=== MODELO FINAL 512-512-256 (teste) ===")
    print(f"F1 macro {f1_score(y_te, pred, average='macro'):.4f}")
    print("Matriz (linha = real, coluna = predito):")
    print(matriz)
    print("\nMaiores confusoes (contagem, real -> predito, fracao da linha):")
    for c in maiores_confusoes(matriz):
        print("  ", c)

    confianca = prob.max(1)
    certos, errados = np.where(pred == y_te)[0], np.where(pred != y_te)[0]
    print(f"\nConfianca media nos acertos {confianca[certos].mean():.3f}"
          f" | nos erros {confianca[errados].mean():.3f}")
    print(f"Erros com confianca > 0,9: {(confianca[errados] > 0.9).sum()} de {len(errados)}")

    rng = np.random.default_rng(0)
    exemplos = {
        "acerto_confiante": [descrever(i, X_te_orig, y_te, prob) for i in
                             rng.choice(certos[confianca[certos] > 0.99], 2, replace=False)],
        "acerto_aspen": [descrever(i, X_te_orig, y_te, prob) for i in
                         rng.choice(certos[y_te[certos] == 4], 1)],
        "erro_confiante": [descrever(i, X_te_orig, y_te, prob) for i in
                           errados[np.argsort(confianca[errados])[::-1][:3]]],
        "em_duvida": [descrever(i, X_te_orig, y_te, prob) for i in
                      errados[np.argsort(confianca[errados])[:1]]],
    }
    for tipo, lista in exemplos.items():
        print(f"\n--- {tipo} ---")
        for e in lista:
            print("  ", e)

    print("\n=== REDE DO DESAFIO 3, 128-64 (retreinada, semente 0) ===")
    torch.manual_seed(0)
    antiga = MLP(X_te_t.shape[1], len(NOMES_CLASSES), camadas_ocultas=CAMADAS_DESAFIO3)
    treinar(antiga, X_tr_t, y_tr_t, X_va_t, y_va_t)
    pred_antiga = probabilidades(antiga, X_te_t).argmax(1)
    matriz_antiga = confusion_matrix(y_te, pred_antiga)
    print(f"F1 macro {f1_score(y_te, pred_antiga, average='macro'):.4f}")
    print(matriz_antiga)
    print("\nRecall por classe: antiga -> final")
    recall = lambda m: m.diagonal() / m.sum(1)
    for nome, a, b in zip(NOMES_CLASSES, recall(matriz_antiga), recall(matriz)):
        print(f"  {nome:18s} {a:.3f} -> {b:.3f}  ({b - a:+.3f})")
    print(f"Erros totais: {(pred_antiga != y_te).sum()} -> {len(errados)}")

    with open("analise_erros.json", "w", encoding="utf-8") as f:
        json.dump({"matriz_final": matriz.tolist(), "matriz_128_64": matriz_antiga.tolist(),
                   "maiores_confusoes": maiores_confusoes(matriz),
                   "exemplos": exemplos}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
