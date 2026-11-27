"""
Padrões e falhas: transforma métricas em achados táticos.
"""

import numpy as np
import pandas as pd

from headcoach.tactics.metricas import forma_do_bloco


def detectar_formacao(posicoes: pd.DataFrame, n_linhas: int = 3, goleiro: str | None = None) -> str:
    """
    Descobre a formação (ex.: "4-4-2") a partir das posições médias.

    Ordenamos os jogadores de linha pelo x médio (de trás para frente) e
    testamos TODAS as formas de cortar essa fila em `n_linhas` grupos
    (com pelo menos 2 jogadores por linha). Ficamos com o corte em que os
    jogadores de cada linha estão mais "alinhados" entre si, ou seja, com a
    menor soma das variâncias de x dentro de cada linha. É um K-Means 1D
    resolvido por força bruta: com 10 jogadores são poucas dezenas de opções.

    Funciona melhor com posições relativas ao centro do time
    (posicoes_medias(..., relativo=True)).
    """
    from itertools import combinations

    p = posicoes.sort_values("minutos", ascending=False).head(11)  # os 11 que mais jogaram
    if goleiro is not None:
        p = p[p["jogador"] != goleiro]
    else:
        p = p.sort_values("x").iloc[1:]  # o mais recuado é o goleiro
    xs = np.sort(p["x"].to_numpy())

    melhor, melhor_custo = None, np.inf
    for cortes in combinations(range(2, len(xs) - 1), n_linhas - 1):  # onde cortar a fila
        grupos = np.split(xs, cortes)
        if min(len(g) for g in grupos) < 2:
            continue
        custo = sum(((g - g.mean()) ** 2).sum() for g in grupos)
        if custo < melhor_custo:
            melhor, melhor_custo = grupos, custo
    return "-".join(str(len(g)) for g in melhor)


def zonas_mais_abertas(
    xs: np.ndarray, ys: np.ndarray, mapa: np.ndarray, n: int = 5,
    x_min: float = -47.0, x_max: float = -10.0, y_max: float = 22.0,
) -> pd.DataFrame:
    """
    As `n` células com MAIOR distância média ao defensor mais próximo,
    olhando só a zona PERIGOSA: em frente ao gol que o time defende
    (x entre x_min e x_max, |y| <= y_max ~ largura da grande área).

    Sem esse recorte, os cantos do campo sempre "ganhariam": eles ficam
    livres em qualquer jogo e não são uma falha tática.
    """
    gx, gy = np.meshgrid(xs, ys)
    df = pd.DataFrame({"x": gx.ravel(), "y": gy.ravel(), "dist_media": mapa.ravel()})
    df = df[(df["x"] >= x_min) & (df["x"] <= x_max) & (df["y"].abs() <= y_max)]
    df["zona"] = df.apply(lambda r: descrever_zona(r["x"], r["y"]), axis=1)
    return df.sort_values("dist_media", ascending=False).head(n).reset_index(drop=True)


def descrever_zona(x: float, y: float) -> str:
    """Nome humano para uma posição (no referencial em que o time defende o gol em x=-53)."""
    if x < -36:
        prof = "dentro/perto da própria área"
    elif x < -18:
        prof = "entrada da própria área (zona 14 / meia-lua)" if abs(y) < 12 else "terço defensivo"
    elif x < 0:
        prof = "intermediária defensiva"
    else:
        prof = "campo de ataque"
    # y > 0 é o lado de cima do campo = esquerda de quem ataca para +x
    lado = "centro" if abs(y) < 12 else ("lado esquerdo deles" if y > 0 else "lado direito deles")
    return f"{prof}, {lado}"


def reorganizacao_pos_perda(df: pd.DataFrame, ev: pd.DataFrame, time: str, segundos: int = 10) -> pd.DataFrame:
    """
    TRANSIÇÃO DEFENSIVA: depois de perder a bola, quanto tempo o time leva
    para ficar compacto de novo?

    Para cada perda de bola do time, olhamos a profundidade do bloco nos
    `segundos` seguintes. Retorna a curva média: segundo -> profundidade (m).
    Comparar com a profundidade típica quando o time já está defendendo diz
    o quão "esticado" ele fica logo após perder a bola (janela para contra-ataque).
    """
    bloco = forma_do_bloco(df, time)["profundidade"]
    perdas = ev[(ev["time"] == time) & (ev["tipo"] == "BALL LOST")]["frame_inicio"]
    curvas = []
    for f in perdas:
        janela = bloco.loc[f : f + segundos * 25]
        if len(janela) == segundos * 25 + 1:
            curvas.append(janela.to_numpy()[::25])  # 1 valor por segundo
    curvas = np.array(curvas)
    return pd.DataFrame({"segundo": np.arange(segundos + 1), "profundidade_media": curvas.mean(axis=0)})
