"""
Rastreamento (tracking) de jogadores, escrito do zero.

O detector olha cada frame isoladamente: ele sabe que "tem uma pessoa aqui",
mas não sabe que é a MESMA pessoa do frame anterior. O rastreador resolve isso
dando um ID fixo a cada jogador ao longo do vídeo. Sem ID não dá para medir
movimento, velocidade, trajetória etc.

Ideia (é a base de algoritmos como SORT, DeepSORT e ByteTrack):
  1. Para cada jogador já conhecido ("trilha"), PREVEMOS onde ele estará agora,
     assumindo que continua com a mesma velocidade.
  2. Calculamos o "custo" de associar cada trilha a cada detecção nova:
     a distância entre a posição prevista e a detecção, e a diferença entre
     a cor da camisa detectada e a cor que essa trilha vem tendo.
  3. Resolvemos a associação ótima com o Algoritmo Húngaro: ele encontra
     os pares trilha<->detecção com a menor soma de custos, sem repetir ninguém.
  4. Detecção sem par = jogador novo (nova trilha).
     Trilha sem par = jogador sumiu (oclusão, saiu do quadro). Mantemos por
     alguns frames antes de desistir dele.

DOIS MODOS
  - PIXELS (sem calibração): distâncias na imagem, divididas pela altura do
    jogador (quem está longe aparece menor). Problema: quando a câmera gira,
    TODO MUNDO "anda" na tela, e a previsão erra.
  - METROS (com homografia): distâncias no campo real. O movimento da câmera
    deixa de importar e podemos usar limites físicos: ninguém corre mais que
    ~10 m/s, então em n frames um jogador anda no máximo ~0,35*n metros.
  O modo é escolhido automaticamente: se as detecções têm `campo` preenchido,
  usamos metros.
"""

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment  # implementação do Algoritmo Húngaro

from headcoach.vision.detector import Deteccao

# Parâmetros do modo METROS. Foram ajustados testando no vídeo de exemplo
# (menos IDs criados, mais jogadores com o mesmo ID do início ao fim, sem
# aumentar a mistura de times dentro de uma trilha). Veja o notebook 03b.
#
# Quanto um jogador pode se deslocar por frame. Um sprint de elite é ~0,35 m/frame
# (32 km/h a 25 fps); usamos 0,5 porque a posição MEDIDA também treme
# (detector + homografia), principalmente do outro lado do campo.
VEL_MAX_M_POR_FRAME = 0.5
# Raio mínimo de busca: o "pé" detectado oscila ~1 m entre frames longe da câmera.
RAIO_BASE_M = 1.5
# O raio de busca cresce enquanto o jogador está sumido, mas só até este número
# de frames (2 s => raio máximo de 1,5 + 0,5*50 = 26,5 m). Sem limite, uma trilha
# perdida há 4 s "procuraria" no campo inteiro e pegaria a pessoa errada.
MAX_FRAMES_RAIO = 50
# APARÊNCIA: cada trilha guarda a cor média da camisa do seu jogador (espaço Lab).
# Diferença de cor acima deste limite = outra pessoa (ex.: árbitro amarelo x jogador
# branco), e o par é proibido. Medimos no vídeo de exemplo: a cor de um mesmo grupo
# varia até ~50 (99% dos casos); grupos diferentes ficam a 64 ou mais.
LIMIAR_COR = 55.0
# Abaixo do limite, a diferença de cor só "desempata" (custo extra de até 0,3).
PESO_COR = 0.3


@dataclass
class Trilha:
    """Um jogador sendo acompanhado ao longo do tempo."""

    id: int
    deteccao: Deteccao  # caixa mais recente
    velocidade: tuple[float, float] = (0.0, 0.0)  # por frame: pixels (modo pixels) ou metros (modo metros)
    frames_sem_ver: int = 0  # há quantos frames não é detectado
    idade: int = 1  # em quantos frames já apareceu
    # deque com tamanho máximo: guarda só as últimas N posições (o "rastro" na imagem)
    historico: deque = field(default_factory=lambda: deque(maxlen=30))
    # votos de time: cada frame a classificação de cor "vota" num time
    votos_time: Counter = field(default_factory=Counter)
    # Posição no CAMPO, em metros, suavizada para exibição (só com homografia)
    posicao_campo: tuple[float, float] | None = None
    # (n_frame, x_m, y_m) das últimas posições no campo: 50 frames = 2 s a 25 fps
    historico_campo: deque = field(default_factory=lambda: deque(maxlen=50))
    # cor média da camisa (Lab), atualizada a cada frame: a "aparência" do jogador
    cor_media: np.ndarray | None = None

    def posicao(self) -> tuple[float, float]:
        """Última posição MEDIDA: em metros se houver, senão o pé em pixels."""
        return self.deteccao.campo if self.deteccao.campo is not None else self.deteccao.pe

    def posicao_prevista(self) -> tuple[float, float]:
        """Onde o jogador deve estar agora, se manteve a velocidade."""
        x, y = self.posicao()
        # Quantos frames se passaram desde a última vez. Limitamos a 10: depois
        # de ~0,4 s sem ver o jogador, "continuar na mesma velocidade" deixa de
        # ser uma boa aposta (ele pode ter parado ou mudado de direção).
        n = min(self.frames_sem_ver + 1, 10)
        return (x + self.velocidade[0] * n, y + self.velocidade[1] * n)

    def atualizar_campo(self, n_frame: int, x: float, y: float, suavizacao: float = 0.7) -> None:
        """
        Guarda a nova posição em metros, suavizada (para desenhar e medir velocidade).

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

    def velocidade_kmh(self, fps: float, janela: int = 25) -> float | None:
        """Velocidade média nos últimos `janela` registros (25 = 1 s), em km/h."""
        if len(self.historico_campo) < 10:
            return None
        recentes = list(self.historico_campo)[-janela:]
        (n0, x0, y0), (n1, x1, y1) = recentes[0], recentes[-1]
        if n1 == n0:
            return None
        kmh = np.hypot(x1 - x0, y1 - y0) / ((n1 - n0) / fps) * 3.6
        return kmh if kmh < 40 else None  # acima disso é erro de medição, não corrida

    @property
    def time(self) -> int | None:
        """Time mais votado até agora (estabiliza a classificação)."""
        if not self.votos_time:
            return None
        return self.votos_time.most_common(1)[0][0]


class Rastreador:
    def __init__(self, distancia_maxima: float = 1.0, max_frames_perdido: int | None = None, suavizacao: float = 0.6):
        """
        distancia_maxima: limite do custo normalizado para aceitar um par.
            Modo pixels: 1.0 = até 1 altura de jogador entre frames.
            Modo metros: 1.0 = até o raio fisicamente possível (RAIO_BASE_M + VEL_MAX * n frames).
        max_frames_perdido: quantos frames uma trilha sobrevive sem ser vista.
            Padrão: 20 (pixels) ou 100 = 4 s (metros). Em metros podemos esperar
            bem mais, porque a previsão não é estragada pelo movimento da câmera
            e a cor da camisa impede reencontrar a pessoa errada.
        suavizacao: peso da velocidade antiga ao atualizar (filtro simples que
            evita que a velocidade "trema" com o ruído do detector).
        """
        self.distancia_maxima = distancia_maxima
        self.max_frames_perdido = max_frames_perdido
        self.suavizacao = suavizacao
        self.trilhas: list[Trilha] = []  # trilhas "vivas"
        self.todas_trilhas: list[Trilha] = []  # histórico de todas que já existiram
        self._proximo_id = 1

    # ------------------------------------------------------------------ custo
    def _custo(self, trilha: Trilha, det: Deteccao, em_metros: bool) -> tuple[float, float]:
        """
        Devolve (custo_total, custo_distancia).

        - custo_distancia decide se o par é POSSÍVEL (precisa ser <= distancia_maxima).
        - custo_total = distância + penalidade de cor, e decide QUEM FICA COM QUEM.

        A cor entra de dois jeitos:
          - diferença GRANDE (outra cor de camisa) => par proibido. Isso impede,
            por exemplo, que a trilha do árbitro "pule" para um jogador quando
            os dois se sobrepõem e o detector só enxerga uma pessoa;
          - diferença pequena => só desempata. Pequenas variações (sombra,
            oclusão parcial) não podem quebrar a trilha.
        """
        px, py = trilha.posicao_prevista()
        x, y = det.campo if em_metros else det.pe
        distancia = np.hypot(x - px, y - py)  # sqrt(dx² + dy²)
        if em_metros:
            n = min(trilha.frames_sem_ver + 1, MAX_FRAMES_RAIO)
            raio = RAIO_BASE_M + VEL_MAX_M_POR_FRAME * n  # quanto ele PODERIA ter andado
            custo_dist = distancia / raio
        else:
            custo_dist = distancia / max(det.altura, 1.0)
        # Aparência: a cor da camisa bate com a cor que essa trilha vem tendo?
        penalidade = 0.0
        if trilha.cor_media is not None and det.cor is not None:
            dif_cor = float(np.linalg.norm(det.cor - trilha.cor_media))
            if dif_cor > LIMIAR_COR and trilha.idade >= 10:
                return np.inf, np.inf  # cor muito diferente: é outra pessoa
            penalidade = PESO_COR * min(dif_cor / LIMIAR_COR, 1.0)
        return custo_dist + penalidade, custo_dist

    def _associar(self, idx_trilhas: list[int], idx_dets: list[int], deteccoes, em_metros) -> list[tuple[int, int]]:
        """Algoritmo Húngaro entre um subconjunto de trilhas e de detecções."""
        if not idx_trilhas or not idx_dets:
            return []
        custos = [[self._custo(self.trilhas[i], deteccoes[j], em_metros) for j in idx_dets] for i in idx_trilhas]
        total = np.array([[c[0] for c in linha] for linha in custos])
        dist = np.array([[c[1] for c in linha] for linha in custos])
        # Pares impossíveis (longe demais) ficam com custo enorme para o Húngaro evitá-los
        total = np.where(dist <= self.distancia_maxima, total, 1e6)
        linhas, colunas = linear_sum_assignment(total)
        # Só aceitamos os pares fisicamente possíveis
        return [(idx_trilhas[a], idx_dets[b]) for a, b in zip(linhas, colunas) if dist[a, b] <= self.distancia_maxima]

    # ------------------------------------------------------------- atualizar
    def atualizar(self, deteccoes: list[Deteccao]) -> list[Trilha]:
        """Recebe as detecções de um frame e devolve as trilhas visíveis nele."""
        em_metros = len(deteccoes) > 0 and all(d.campo is not None for d in deteccoes)
        limite_perdido = self.max_frames_perdido or (100 if em_metros else 20)

        # --- Associação em CASCATA (ideia do DeepSORT/ByteTrack):
        # 1º as trilhas vistas no frame anterior (previsão mais confiável),
        # 2º as que estavam perdidas, só com as detecções que sobraram.
        # Sem isso, uma trilha perdida (com raio de busca grande) poderia
        # "roubar" a detecção de um jogador que estava sendo visto normalmente.
        todas_dets = list(range(len(deteccoes)))
        ativas = [i for i, t in enumerate(self.trilhas) if t.frames_sem_ver == 0]
        perdidas = [i for i, t in enumerate(self.trilhas) if t.frames_sem_ver > 0]
        pares = self._associar(ativas, todas_dets, deteccoes, em_metros)
        sobraram = [j for j in todas_dets if j not in {j for _, j in pares}]
        pares += self._associar(perdidas, sobraram, deteccoes, em_metros)

        trilhas_usadas = {i for i, _ in pares}
        deteccoes_usadas = {j for _, j in pares}

        # --- Atualiza as trilhas que encontraram par
        for i, j in pares:
            trilha, det = self.trilhas[i], deteccoes[j]
            n = trilha.frames_sem_ver + 1
            antes = trilha.posicao()
            agora = det.campo if em_metros else det.pe
            # nova velocidade medida = deslocamento / frames passados
            vx, vy = (agora[0] - antes[0]) / n, (agora[1] - antes[1]) / n
            a = self.suavizacao
            trilha.velocidade = (a * trilha.velocidade[0] + (1 - a) * vx, a * trilha.velocidade[1] + (1 - a) * vy)
            trilha.deteccao = det
            if det.cor is not None:  # média móvel da cor: aprende a aparência do jogador
                trilha.cor_media = det.cor if trilha.cor_media is None else 0.9 * trilha.cor_media + 0.1 * det.cor
            trilha.frames_sem_ver = 0
            trilha.idade += 1
            trilha.historico.append(det.pe)

        # --- Passo 4a: trilhas sem par envelhecem; removemos as que sumiram há muito tempo
        for i, trilha in enumerate(self.trilhas):
            if i not in trilhas_usadas:
                trilha.frames_sem_ver += 1
        self.trilhas = [t for t in self.trilhas if t.frames_sem_ver <= limite_perdido]

        # --- Passo 4b: detecções sem par viram jogadores novos
        for j, det in enumerate(deteccoes):
            if j not in deteccoes_usadas:
                nova = Trilha(id=self._proximo_id, deteccao=det, cor_media=det.cor)
                nova.historico.append(det.pe)
                self.trilhas.append(nova)
                self.todas_trilhas.append(nova)
                self._proximo_id += 1

        # Devolve só quem foi visto NESTE frame
        return [t for t in self.trilhas if t.frames_sem_ver == 0]
