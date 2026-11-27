"""
Rastreamento (tracking) de jogadores, escrito do zero.

O detector olha cada frame isoladamente: ele sabe que "tem uma pessoa aqui",
mas não sabe que é a MESMA pessoa do frame anterior. O rastreador resolve isso
dando um ID fixo a cada jogador ao longo do vídeo. Sem ID não dá para medir
movimento, velocidade, trajetória etc.

Ideia (é a base de algoritmos como SORT e ByteTrack):
  1. Para cada jogador já conhecido ("trilha"), PREVEMOS onde ele estará agora,
     assumindo que continua com a mesma velocidade.
  2. Calculamos o "custo" de associar cada trilha a cada detecção nova:
     a distância entre a posição prevista e a detecção (normalizada pela
     altura do jogador, porque quem está longe da câmera aparece menor).
  3. Resolvemos a associação ótima com o Algoritmo Húngaro: ele encontra
     os pares trilha<->detecção com a menor soma de custos, sem repetir ninguém.
  4. Detecção sem par = jogador novo (nova trilha).
     Trilha sem par = jogador sumiu (oclusão, saiu do quadro). Mantemos por
     alguns frames antes de desistir dele.
"""

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment  # implementação do Algoritmo Húngaro

from headcoach.vision.detector import Deteccao


@dataclass
class Trilha:
    """Um jogador sendo acompanhado ao longo do tempo."""

    id: int
    deteccao: Deteccao  # caixa mais recente
    velocidade: tuple[float, float] = (0.0, 0.0)  # pixels por frame (vx, vy)
    frames_sem_ver: int = 0  # há quantos frames não é detectado
    idade: int = 1  # em quantos frames já apareceu
    # deque com tamanho máximo: guarda só as últimas N posições (o "rastro")
    historico: deque = field(default_factory=lambda: deque(maxlen=30))
    # votos de time: cada frame a classificação de cor "vota" num time
    votos_time: Counter = field(default_factory=Counter)
    # Posição no CAMPO, em metros (preenchida só quando há homografia)
    posicao_campo: tuple[float, float] | None = None
    # (n_frame, x_m, y_m) das últimas posições no campo: 50 frames = 2 s a 25 fps
    historico_campo: deque = field(default_factory=lambda: deque(maxlen=50))

    def atualizar_campo(self, n_frame: int, x: float, y: float, suavizacao: float = 0.7) -> None:
        """
        Guarda a nova posição em metros, suavizada.

        O "pé" da caixa treme alguns pixels de um frame para o outro; do outro
        lado do campo, 3 pixels podem ser 1 metro. A média móvel exponencial
        (nova = a*antiga + (1-a)*medida) amortece esse tremor.
        """
        if self.posicao_campo is not None:
            a = suavizacao
            x = a * self.posicao_campo[0] + (1 - a) * x
            y = a * self.posicao_campo[1] + (1 - a) * y
        self.posicao_campo = (x, y)
        self.historico_campo.append((n_frame, x, y))

    def velocidade_kmh(self, fps: float, janela: int = 12) -> float | None:
        """Velocidade média nos últimos `janela` registros, em km/h."""
        if len(self.historico_campo) < 2:
            return None
        recentes = list(self.historico_campo)[-janela:]
        (n0, x0, y0), (n1, x1, y1) = recentes[0], recentes[-1]
        if n1 == n0:
            return None
        metros_por_segundo = np.hypot(x1 - x0, y1 - y0) / ((n1 - n0) / fps)
        return metros_por_segundo * 3.6

    @property
    def time(self) -> int | None:
        """Time mais votado até agora (estabiliza a classificação)."""
        if not self.votos_time:
            return None
        return self.votos_time.most_common(1)[0][0]

    def posicao_prevista(self) -> tuple[float, float]:
        """Onde o pé do jogador deve estar agora, se manteve a velocidade."""
        x, y = self.deteccao.pe
        n = self.frames_sem_ver + 1  # quantos frames se passaram desde a última vez
        return (x + self.velocidade[0] * n, y + self.velocidade[1] * n)


class Rastreador:
    def __init__(self, distancia_maxima: float = 1.0, max_frames_perdido: int = 20, suavizacao: float = 0.6):
        """
        distancia_maxima: maior distância aceita para associar (em "alturas de
            jogador"). 1.0 = o jogador pode ter se movido até 1 altura do corpo
            entre frames. Acima disso, consideramos que não é o mesmo.
        max_frames_perdido: quantos frames uma trilha sobrevive sem ser vista.
        suavizacao: peso da velocidade antiga ao atualizar (filtro simples que
            evita que a velocidade "trema" com o ruído do detector).
        """
        self.distancia_maxima = distancia_maxima
        self.max_frames_perdido = max_frames_perdido
        self.suavizacao = suavizacao
        self.trilhas: list[Trilha] = []  # trilhas "vivas"
        self.todas_trilhas: list[Trilha] = []  # histórico de todas que já existiram
        self._proximo_id = 1

    def atualizar(self, deteccoes: list[Deteccao]) -> list[Trilha]:
        """Recebe as detecções de um frame e devolve as trilhas visíveis nele."""
        # --- Passo 1 e 2: matriz de custo (linhas = trilhas, colunas = detecções)
        custo = np.full((len(self.trilhas), len(deteccoes)), np.inf)
        for i, trilha in enumerate(self.trilhas):
            px, py = trilha.posicao_prevista()
            for j, det in enumerate(deteccoes):
                dx, dy = det.pe[0] - px, det.pe[1] - py
                distancia = np.hypot(dx, dy)  # sqrt(dx² + dy²)
                custo[i, j] = distancia / max(det.altura, 1.0)

        # --- Passo 3: Algoritmo Húngaro
        pares = []
        if custo.size > 0:
            # Ele não aceita infinito, então trocamos por um número enorme
            linhas, colunas = linear_sum_assignment(np.where(np.isinf(custo), 1e6, custo))
            # Só aceitamos os pares "baratos" o suficiente
            pares = [(i, j) for i, j in zip(linhas, colunas) if custo[i, j] <= self.distancia_maxima]

        trilhas_usadas = {i for i, _ in pares}
        deteccoes_usadas = {j for _, j in pares}

        # --- Atualiza as trilhas que encontraram par
        for i, j in pares:
            trilha, det = self.trilhas[i], deteccoes[j]
            n = trilha.frames_sem_ver + 1
            # nova velocidade medida = deslocamento / frames passados
            vx = (det.pe[0] - trilha.deteccao.pe[0]) / n
            vy = (det.pe[1] - trilha.deteccao.pe[1]) / n
            a = self.suavizacao
            trilha.velocidade = (a * trilha.velocidade[0] + (1 - a) * vx, a * trilha.velocidade[1] + (1 - a) * vy)
            trilha.deteccao = det
            trilha.frames_sem_ver = 0
            trilha.idade += 1
            trilha.historico.append(det.pe)

        # --- Passo 4a: trilhas sem par envelhecem; removemos as que sumiram há muito tempo
        for i, trilha in enumerate(self.trilhas):
            if i not in trilhas_usadas:
                trilha.frames_sem_ver += 1
        self.trilhas = [t for t in self.trilhas if t.frames_sem_ver <= self.max_frames_perdido]

        # --- Passo 4b: detecções sem par viram jogadores novos
        for j, det in enumerate(deteccoes):
            if j not in deteccoes_usadas:
                nova = Trilha(id=self._proximo_id, deteccao=det)
                nova.historico.append(det.pe)
                self.trilhas.append(nova)
                self.todas_trilhas.append(nova)
                self._proximo_id += 1

        # Devolve só quem foi visto NESTE frame
        return [t for t in self.trilhas if t.frames_sem_ver == 0]
