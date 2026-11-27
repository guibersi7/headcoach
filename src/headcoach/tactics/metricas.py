"""
Métricas táticas calculadas a partir de tracking (posições em metros).

Convenção: o time analisado ataca para +x. Para o visitante (que ataca para
-x), espelhamos o campo antes de medir, assim TODAS as métricas usam o mesmo
referencial: x pequeno = perto do próprio gol, x grande = perto do gol rival.
"""

import numpy as np
import pandas as pd

from headcoach.tracking.metrica import goleiro, jogadores


def posicoes_time(df: pd.DataFrame, time: str, incluir_goleiro: bool = False) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Retorna duas matrizes (frames x jogadores): X e Y de cada jogador de linha,
    já no referencial "ataca para +x". Jogadores fora de campo ficam NaN.
    """
    nomes = jogadores(df, time)
    if not incluir_goleiro:
        gk = goleiro(df, time)
        nomes = [n for n in nomes if n != gk]
    X = df[[f"{n}_x" for n in nomes]].to_numpy()
    Y = df[[f"{n}_y" for n in nomes]].to_numpy()
    if time == "Away":  # espelha para o visitante também "atacar para +x"
        X, Y = -X, -Y
    return X, Y, nomes


def forma_do_bloco(df: pd.DataFrame, time: str, formacao: tuple[int, ...] = (4, 4, 2)) -> pd.DataFrame:
    """
    Para cada frame, mede o "desenho" do time (sem o goleiro):

      altura_defesa : x médio da linha defensiva (quanto MAIOR, mais adiantada)
      altura_ataque : x médio da linha mais avançada
      profundidade  : distância entre a linha de defesa e a de ataque (m)
      largura       : distância entre o jogador mais aberto de cada lado (m)
      dist_def_meio : espaço entre a defesa e o meio-campo (m)
      dist_meio_ata : espaço entre o meio e o ataque (m)
      area          : área aproximada ocupada (profundidade x largura, m²)

    `formacao` diz quantos jogadores há em cada linha, de trás para frente.
    Ordenamos os jogadores pelo x em cada frame e "fatiamos" na formação:
    os 4 mais recuados = defesa, os 4 seguintes = meio, os 2 últimos = ataque.
    """
    X, Y, _ = posicoes_time(df, time)
    # np.sort ordena cada linha (frame) do menor x para o maior; NaN vai para o fim
    Xs = np.sort(X, axis=1)
    limites = np.cumsum((0,) + formacao)  # ex.: (0, 4, 8, 10)
    linhas = [np.nanmean(Xs[:, a:b], axis=1) for a, b in zip(limites[:-1], limites[1:])]
    defesa, ataque = linhas[0], linhas[-1]

    out = pd.DataFrame(index=df.index)
    out["altura_defesa"] = defesa
    out["altura_ataque"] = ataque
    out["profundidade"] = ataque - defesa
    out["largura"] = np.nanmax(Y, axis=1) - np.nanmin(Y, axis=1)
    if len(linhas) >= 3:
        out["dist_def_meio"] = linhas[1] - linhas[0]
        out["dist_meio_ata"] = linhas[-1] - linhas[-2]
    out["area"] = out["profundidade"] * out["largura"]
    return out


def mapa_de_espacos(
    df: pd.DataFrame,
    time_defensor: str,
    frames: pd.Index,
    tamanho_celula: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    "Onde o time deixa espaço quando defende?"

    Dividimos o campo numa grade de células. Para cada frame e cada célula,
    medimos a distância até o defensor MAIS PRÓXIMO. Fazendo a média em vários
    frames de fase defensiva, as células com valor alto são zonas que costumam
    ficar desprotegidas: candidatas a serem atacadas.

    Retorna (xs, ys, distancia_media[len(ys), len(xs)]), no referencial em que
    o time defensor ataca para +x (ou seja, o gol dele fica em x = -53).
    """
    X, Y, _ = posicoes_time(df.loc[frames], time_defensor, incluir_goleiro=True)
    xs = np.arange(-53 + tamanho_celula / 2, 53, tamanho_celula)
    ys = np.arange(-34 + tamanho_celula / 2, 34, tamanho_celula)
    gx, gy = np.meshgrid(xs, ys)  # coordenadas de cada célula
    soma = np.zeros_like(gx)
    contagem = 0
    for x_f, y_f in zip(X, Y):  # um frame por vez
        ok = ~np.isnan(x_f)
        if ok.sum() < 8:
            continue
        # distância de cada célula (gx, gy) a cada jogador -> (ny, nx, n_jogadores)
        d = np.hypot(gx[..., None] - x_f[ok], gy[..., None] - y_f[ok])
        soma += d.min(axis=2)  # fica com o defensor mais próximo
        contagem += 1
    return xs, ys, soma / max(contagem, 1)


def posicoes_medias(df: pd.DataFrame, time: str, frames: pd.Index | None = None, relativo: bool = False) -> pd.DataFrame:
    """
    Posição média de cada jogador (no referencial 'ataca para +x').

    relativo=True: mede a posição em relação ao CENTRO do time naquele frame
    (média dos jogadores de linha). Isso remove o "sobe e desce" do bloco inteiro,
    que borra as médias, e deixa só o desenho: quem fica atrás/à frente de quem.
    Bom para detectar formação.
    """
    sub = df if frames is None else df.loc[frames]
    X, Y, nomes = posicoes_time(sub, time, incluir_goleiro=True)
    if relativo:
        gk = goleiro(df, time)
        linha = [i for i, n in enumerate(nomes) if n != gk]
        X = X - np.nanmean(X[:, linha], axis=1, keepdims=True)
        Y = Y - np.nanmean(Y[:, linha], axis=1, keepdims=True)
    return pd.DataFrame({"jogador": nomes, "x": np.nanmean(X, axis=0), "y": np.nanmean(Y, axis=0),
                         "minutos": (~np.isnan(X)).sum(axis=0) / 25 / 60}).query("minutos > 1")
