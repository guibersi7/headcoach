"""
Dados de tracking da Metrica Sports (amostra gratuita: github.com/metrica-sports/sample-data).

Tracking = posição (x, y) de TODOS os jogadores e da bola, 25 vezes por segundo.
Um jogo inteiro tem ~145 mil frames. É o mesmo tipo de dado que a nossa
Fase 3 (visão computacional) vai gerar a partir de vídeo.

Formato original: coordenadas de 0 a 1. Convertemos para METROS, com o
centro do campo em (0, 0):
    x: de -53 (fundo esquerdo) a +53 (fundo direito)   campo de 106 m
    y: de -34 (lateral de baixo) a +34 (lateral de cima) campo de 68 m
E viramos o 2º tempo para que o time da casa ataque SEMPRE para a direita (+x).
"""

from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

COMPRIMENTO, LARGURA = 106.0, 68.0
URL_BASE = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data"
PASTA = Path(__file__).resolve().parents[3] / "data" / "raw" / "metrica"


def baixar_jogo_exemplo(jogo: int = 1) -> Path:
    """Baixa os CSVs do jogo de exemplo (só na primeira vez)."""
    pasta = PASTA
    pasta.mkdir(parents=True, exist_ok=True)
    nome = f"Sample_Game_{jogo}"
    for arquivo in [f"{nome}_RawTrackingData_Home_Team.csv", f"{nome}_RawTrackingData_Away_Team.csv", f"{nome}_RawEventsData.csv"]:
        destino = pasta / arquivo
        if not destino.exists():
            print(f"Baixando {arquivo}...")
            urlretrieve(f"{URL_BASE}/{nome}/{arquivo}", destino)
    return pasta


def _ler_tracking_time(caminho: Path, time: str) -> pd.DataFrame:
    """
    O CSV tem 3 linhas de cabeçalho; a 3ª tem 'Player11' seguido de uma coluna
    vazia (o x e o y do jogador ficam lado a lado). Renomeamos para
    'Home_11_x', 'Home_11_y', ..., 'ball_x', 'ball_y'.
    """
    cabecalho = pd.read_csv(caminho, skiprows=2, nrows=0).columns
    nomes = []
    for i, col in enumerate(cabecalho):
        if col.startswith("Player"):
            numero = col.replace("Player", "")
            nomes += [f"{time}_{numero}_x", f"{time}_{numero}_y"]
        elif col == "Ball":
            nomes += ["ball_x", "ball_y"]
        elif not col.startswith("Unnamed"):
            nomes.append({"Period": "periodo", "Frame": "frame", "Time [s]": "tempo"}[col])
    df = pd.read_csv(caminho, skiprows=3, header=None, names=nomes)
    return df.set_index("frame")


def para_metros(df: pd.DataFrame) -> pd.DataFrame:
    """De 0..1 para metros com o centro em (0,0). y invertido (no CSV, y cresce para baixo)."""
    df = df.copy()
    for col in df.columns:
        if col.endswith("_x"):
            df[col] = (df[col] - 0.5) * COMPRIMENTO
        elif col.endswith("_y"):
            df[col] = -(df[col] - 0.5) * LARGURA
    return df


def direcao_unica(df: pd.DataFrame) -> pd.DataFrame:
    """No 2º tempo os times trocam de lado; espelhamos para manter a direção de ataque."""
    df = df.copy()
    segundo = df["periodo"] == 2
    colunas_xy = [c for c in df.columns if c.endswith("_x") or c.endswith("_y")]
    df.loc[segundo, colunas_xy] *= -1
    return df


def carregar_tracking(jogo: int = 1) -> pd.DataFrame:
    """DataFrame com uma linha por frame e colunas Home_*, Away_*, ball_* (em metros)."""
    pasta = baixar_jogo_exemplo(jogo)
    casa = _ler_tracking_time(pasta / f"Sample_Game_{jogo}_RawTrackingData_Home_Team.csv", "Home")
    fora = _ler_tracking_time(pasta / f"Sample_Game_{jogo}_RawTrackingData_Away_Team.csv", "Away")
    df = casa.join(fora.drop(columns=["periodo", "tempo", "ball_x", "ball_y"]))
    df = direcao_unica(para_metros(df))
    # Detalhe deste jogo: a casa começa defendendo o lado ESQUERDO, então ataca para +x. Bom.
    return df


def carregar_eventos(jogo: int = 1) -> pd.DataFrame:
    """Eventos (passes, chutes...) com as mesmas convenções de coordenadas do tracking."""
    pasta = baixar_jogo_exemplo(jogo)
    ev = pd.read_csv(pasta / f"Sample_Game_{jogo}_RawEventsData.csv")
    ev.columns = ["time", "tipo", "subtipo", "periodo", "frame_inicio", "tempo_inicio",
                  "frame_fim", "tempo_fim", "de", "para", "x_inicio", "y_inicio", "x_fim", "y_fim"]
    for c in ["x_inicio", "x_fim"]:
        ev[c] = (ev[c] - 0.5) * COMPRIMENTO
    for c in ["y_inicio", "y_fim"]:
        ev[c] = -(ev[c] - 0.5) * LARGURA
    segundo = ev["periodo"] == 2
    ev.loc[segundo, ["x_inicio", "x_fim", "y_inicio", "y_fim"]] *= -1
    return ev


def jogadores(df: pd.DataFrame, time: str) -> list[str]:
    """Prefixos dos jogadores de um time, ex.: ['Home_11', 'Home_1', ...]."""
    return sorted({c.rsplit("_", 1)[0] for c in df.columns if c.startswith(time + "_")})


def goleiro(df: pd.DataFrame, time: str) -> str:
    """O goleiro é quem fica, em média, mais perto do próprio gol no 1º tempo."""
    primeiros = df[df["periodo"] == 1].iloc[:500]
    medias = {j: primeiros[f"{j}_x"].mean() for j in jogadores(df, time)}
    medias = {j: x for j, x in medias.items() if not np.isnan(x)}
    # casa ataca para +x (gol próprio em -x); visitante o contrário
    return min(medias, key=medias.get) if time == "Home" else max(medias, key=medias.get)


def posse_por_frame(df: pd.DataFrame, ev: pd.DataFrame) -> pd.Series:
    """
    Qual time tem a bola em cada frame ('Home', 'Away' ou NaN em bola parada/fora).

    Cada evento com bola diz quem tinha a posse de frame_inicio até frame_fim.
    Preenchemos os buracos entre eventos com o último time conhecido
    (ffill = forward fill = "repete o último valor para frente").
    """
    posse = pd.Series(np.nan, index=df.index, dtype=object)
    com_bola = ev[ev["tipo"].isin(["PASS", "BALL LOST", "SHOT", "RECOVERY", "SET PIECE"])]
    for _, e in com_bola.iterrows():
        posse.loc[e["frame_inicio"] : max(e["frame_fim"], e["frame_inicio"])] = e["time"]
    return posse.ffill()
