"""
Dados de evento da StatsBomb (gratuitos: github.com/statsbomb/open-data).

"Evento" = cada ação com bola registrada por analistas: passe, condução,
finalização, desarme, pressão... com quem fez, onde (x, y), quando e o resultado.

Sistema de coordenadas da StatsBomb:
  - campo de 120 x 80 (unidades ~ jardas)
  - x = 0 é a linha de fundo do PRÓPRIO time, x = 120 é o gol adversário
    (ou seja, todo time sempre ataca da esquerda para a direita)
  - y = 0 é a lateral de cima, y = 80 a de baixo
"""

import warnings

import pandas as pd
from statsbombpy import sb

# statsbombpy avisa que estamos sem credenciais (só usamos os dados abertos)
warnings.filterwarnings("ignore", message=".*credentials.*")

COMPRIMENTO, LARGURA = 120, 80


def competicoes() -> pd.DataFrame:
    """Lista competições/temporadas disponíveis de graça."""
    return sb.competitions()


def jogos(competicao_id: int, temporada_id: int) -> pd.DataFrame:
    return sb.matches(competition_id=competicao_id, season_id=temporada_id)


def eventos(jogo_id: int) -> pd.DataFrame:
    """Todos os eventos de um jogo, já com colunas x e y separadas."""
    ev = sb.events(match_id=jogo_id)
    # 'location' vem como lista [x, y]; separamos em duas colunas numéricas
    ev["x"] = ev["location"].apply(lambda p: p[0] if isinstance(p, list) else None)
    ev["y"] = ev["location"].apply(lambda p: p[1] if isinstance(p, list) else None)
    return ev.sort_values(["period", "minute", "second", "index"]).reset_index(drop=True)


def minuto_primeira_substituicao(ev: pd.DataFrame, time: str) -> float:
    """Até quando o time jogou com os 11 iniciais (útil para a rede de passes)."""
    subs = ev[(ev["type"] == "Substitution") & (ev["team"] == time)]
    if subs.empty:
        return float("inf")
    return float(subs["minute"].min())


def rede_de_passes(ev: pd.DataFrame, time: str, ate_minuto: float | None = None):
    """
    Monta a rede de passes de um time.

    Retorna:
      posicoes: uma linha por jogador com a posição média de onde ele tocou
                na bola (x, y) e quantos passes participou (n)
      conexoes: uma linha por par (passador, recebedor) com quantos passes
                trocaram (n)

    Por padrão vai só até a primeira substituição, para a rede mostrar um
    "desenho" estável do time (os 11 que começaram).
    """
    if ate_minuto is None:
        ate_minuto = minuto_primeira_substituicao(ev, time)
    passes = ev[
        (ev["type"] == "Pass")
        & (ev["team"] == time)
        & (ev["pass_outcome"].isna())  # na StatsBomb, outcome vazio = passe certo
        & (ev["minute"] < ate_minuto)
    ].copy()

    # posição média = média de onde o jogador passou E de onde recebeu a bola
    passou = passes[["player", "x", "y"]]
    recebeu = passes[["pass_recipient", "pass_end_location"]].rename(columns={"pass_recipient": "player"})
    recebeu["x"] = recebeu["pass_end_location"].str[0]
    recebeu["y"] = recebeu["pass_end_location"].str[1]
    toques = pd.concat([passou, recebeu[["player", "x", "y"]]])
    posicoes = toques.groupby("player").agg(x=("x", "mean"), y=("y", "mean"), n=("x", "size")).reset_index()

    conexoes = (
        passes.groupby(["player", "pass_recipient"]).size().reset_index(name="n")
        .rename(columns={"player": "passador", "pass_recipient": "recebedor"})
    )
    return posicoes, conexoes


def perdas_e_recuperacoes(ev: pd.DataFrame, time: str) -> pd.DataFrame:
    """
    Onde o time PERDE a bola e onde RECUPERA.
      perda: passe errado, desarme sofrido (Dispossessed), domínio ruim (Miscontrol)
      recuperação: Ball Recovery, interceptação
    """
    do_time = ev[ev["team"] == time]
    passe_errado = (do_time["type"] == "Pass") & do_time["pass_outcome"].isin(["Incomplete", "Out", "Pass Offside"])
    perdeu = passe_errado | do_time["type"].isin(["Dispossessed", "Miscontrol"])
    recuperou = do_time["type"].isin(["Ball Recovery", "Interception"])
    out = pd.concat([
        do_time[perdeu].assign(acao="perda"),
        do_time[recuperou].assign(acao="recuperação"),
    ])
    return out[["minute", "player", "type", "x", "y", "acao"]].dropna(subset=["x"])


def ppda(ev: pd.DataFrame, time_que_pressiona: str) -> float:
    """
    PPDA (Passes Per Defensive Action): mede a intensidade da pressão.

      PPDA = passes do ADVERSÁRIO nos 60% do campo dele
             ÷ ações defensivas do NOSSO time nessa mesma região

    Quanto MENOR, mais o time pressiona (deixa o rival trocar poucos passes
    antes de tentar roubar). Referência: ~8 é pressão alta forte, ~15 é passivo.
    """
    rival = ev[(ev["team"] != time_que_pressiona) & ev["team"].notna()]
    nos = ev[ev["team"] == time_que_pressiona]
    # Coordenadas são do ponto de vista de quem executa a ação:
    # passes do rival com x < 72 => no campo de defesa dele (60% de 120 = 72)
    passes_rival = rival[(rival["type"] == "Pass") & (rival["x"] < 72)]
    # nossas ações com x > 48 => mesma região, vista do nosso lado (120 - 72 = 48)
    acoes = nos[nos["type"].isin(["Duel", "Interception", "Foul Committed"]) & (nos["x"] > 48)]
    return len(passes_rival) / max(len(acoes), 1)
