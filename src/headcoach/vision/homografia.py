"""
Homografia: converter pixels da imagem em METROS no campo.

O PROBLEMA
A câmera vê o campo em perspectiva: 10 metros perto da câmera ocupam muito
mais pixels do que 10 metros do outro lado. Então distâncias e velocidades
em pixels não significam nada taticamente.

A SOLUÇÃO
O gramado é um PLANO. Toda transformação entre um plano no mundo e a imagem
de uma câmera é uma HOMOGRAFIA: uma matriz 3x3, H, tal que

        [x_campo * w]       [u]
        [y_campo * w] = H @ [v]      (u, v) = pixel na imagem
        [     w     ]       [1]

Para obter (x, y) dividimos as duas primeiras componentes pela terceira (w).
Esse "dividir por w" é o que cria o efeito de perspectiva.

H tem 9 números, mas a escala não importa (H e 2H dão o mesmo resultado),
então há 8 incógnitas. Cada ponto (pixel <-> metro) dá 2 equações.
Logo, 4 pontos bastam (desde que 3 deles não estejam na mesma reta).

ESTE ARQUIVO TEM TRÊS PARTES
1. `homografia_dlt`: calcula H a partir de pontos clicados (álgebra linear pura).
2. `refinar_homografia`: ajusta H automaticamente para as linhas do modelo
   coincidirem com as linhas brancas do vídeo (corrige cliques imprecisos).
3. `AcompanhadorCamera`: quando a câmera gira/dá zoom, atualiza H frame a frame.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares

from headcoach.vision.campo import mascara_campo
from headcoach.vision.modelo_campo import ModeloCampo

# =============================================================================
# 1. Homografia a partir de pontos (DLT: Direct Linear Transform)
# =============================================================================


def _normalizacao(pts: np.ndarray) -> np.ndarray:
    """
    Matriz que move os pontos para média 0 e distância média sqrt(2) da origem.

    Por quê? Pixels vão até ~1900 e metros até ~50. Misturar escalas tão
    diferentes deixa a conta numericamente instável. Normalizar antes e
    "desnormalizar" depois é o truque de Hartley, padrão em visão computacional.
    """
    media = pts.mean(axis=0)
    dist = np.linalg.norm(pts - media, axis=1).mean()
    s = np.sqrt(2) / dist
    return np.array([[s, 0, -s * media[0]], [0, s, -s * media[1]], [0, 0, 1]])


def homografia_dlt(pts_origem: np.ndarray, pts_destino: np.ndarray) -> np.ndarray:
    """
    Calcula H (3x3) tal que pts_destino ~ H @ pts_origem, com 4+ pares de pontos.

    Para cada par (u, v) -> (x, y), a equação x = (h1·p)/(h3·p), y = (h2·p)/(h3·p)
    (com p = [u, v, 1]) vira, multiplicando cruzado, duas equações LINEARES em h:

        [u v 1  0 0 0  -x*u -x*v -x] · h = 0
        [0 0 0  u v 1  -y*u -y*v -y] · h = 0

    Empilhando todas, temos A·h = 0. A melhor solução (mínimos quadrados, com
    |h| = 1) é o vetor singular de A com o MENOR valor singular, que o SVD nos dá.
    """
    o = np.asarray(pts_origem, float)
    d = np.asarray(pts_destino, float)
    if len(o) < 4:
        raise ValueError("São necessários pelo menos 4 pontos.")
    To, Td = _normalizacao(o), _normalizacao(d)
    o_n = aplicar(To, o)
    d_n = aplicar(Td, d)

    linhas = []
    for (u, v), (x, y) in zip(o_n, d_n):
        linhas.append([u, v, 1, 0, 0, 0, -x * u, -x * v, -x])
        linhas.append([0, 0, 0, u, v, 1, -y * u, -y * v, -y])
    A = np.array(linhas)
    _, _, Vt = np.linalg.svd(A)
    H_n = Vt[-1].reshape(3, 3)  # última linha de Vt = menor valor singular

    H = np.linalg.inv(Td) @ H_n @ To  # desfaz a normalização
    return H / H[2, 2]


def aplicar(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Aplica H a uma lista de pontos (N, 2). Devolve (N, 2)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    homog = np.column_stack([pts, np.ones(len(pts))]) @ H.T  # (N, 3)
    return homog[:, :2] / homog[:, 2:3]  # divide por w


def erro_reprojecao(H: np.ndarray, pts_img: np.ndarray, pts_campo: np.ndarray) -> np.ndarray:
    """Distância (em metros) entre onde H leva cada pixel e onde ele deveria cair."""
    return np.linalg.norm(aplicar(H, pts_img) - np.asarray(pts_campo), axis=1)


# =============================================================================
# 2. Refinamento automático pelas linhas do campo
# =============================================================================


def mascara_linhas(frame: np.ndarray, caixas: list | None = None) -> np.ndarray:
    """
    Pixels das linhas brancas pintadas no gramado.

    - "Top-hat": realça estruturas finas e mais claras que a vizinhança
      (exatamente o que uma linha pintada é).
    - Só dentro do campo (máscara do gramado, levemente "engordada": as
      linhas laterais ficam bem na borda do verde e não podem ser cortadas).
    - Apaga as caixas dos jogadores (camisas brancas não são linhas!).
    """
    cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(cinza, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
    _, linhas = cv2.threshold(tophat, 25, 255, cv2.THRESH_BINARY)
    linhas &= cv2.dilate(mascara_campo(frame), np.ones((9, 9), np.uint8))
    for c in caixas or []:
        cv2.rectangle(linhas, (int(c.x1) - 5, int(c.y1) - 5), (int(c.x2) + 5, int(c.y2) + 5), 0, -1)
    return linhas


def refinar_homografia(
    H_img_para_campo: np.ndarray,
    frame: np.ndarray,
    modelo: ModeloCampo | None = None,
    caixas: list | None = None,
    escala_robusta: float = 4.0,
) -> tuple[np.ndarray, float]:
    """
    Ajusta H para que as linhas do MODELO, projetadas na imagem, caiam em cima
    das linhas BRANCAS detectadas no vídeo.

    Como medir "em cima"? Com a TRANSFORMADA DE DISTÂNCIA: uma imagem em que
    cada pixel guarda a distância até a linha branca mais próxima. Projetamos
    centenas de pontos das linhas do modelo e lemos essa distância em cada um.
    Queremos que todas sejam ~0.

    Como mexer em H? Em vez de mexer nos 9 números de H (escalas muito
    diferentes entre si), escolhemos 4 pontos-âncora na imagem e deixamos o
    otimizador mover esses 4 pontos alguns pixels. Cada posição dos 4 pontos
    define uma homografia nova. São 8 parâmetros, todos em pixels: fácil de otimizar.

    Retorna (H refinada, erro médio em pixels).
    """
    modelo = modelo or ModeloCampo()
    altura, largura = frame.shape[:2]
    linhas = mascara_linhas(frame, caixas)
    # distância de cada pixel até a linha branca mais próxima
    dist = cv2.distanceTransform(255 - linhas, cv2.DIST_L2, 5)

    pts_modelo = np.vstack(modelo.linhas(passo=0.5))
    H_campo_para_img = np.linalg.inv(H_img_para_campo)

    # Âncoras: 4 pontos na parte de baixo/central da imagem (onde quase sempre há gramado)
    ancoras_img = np.array([[0.2 * largura, 0.45 * altura], [0.8 * largura, 0.45 * altura],
                            [0.8 * largura, 0.85 * altura], [0.2 * largura, 0.85 * altura]])
    ancoras_campo = aplicar(H_img_para_campo, ancoras_img)  # ficam FIXAS no campo

    def homografia_de(params):
        img = ancoras_img + params.reshape(4, 2)
        return cv2.getPerspectiveTransform(img.astype(np.float32), ancoras_campo.astype(np.float32))

    # Só usamos os pontos do modelo que, no chute inicial, caem dentro da imagem
    # E sobre o gramado (uma linha escondida atrás de uma placa não ajuda).
    proj0 = aplicar(H_campo_para_img, pts_modelo)
    visiveis = (proj0[:, 0] > 2) & (proj0[:, 0] < largura - 3) & (proj0[:, 1] > 2) & (proj0[:, 1] < altura - 3)
    gramado = cv2.dilate(mascara_campo(frame), np.ones((25, 25), np.uint8))
    xi = np.clip(proj0[:, 0], 0, largura - 1).astype(int)
    yi = np.clip(proj0[:, 1], 0, altura - 1).astype(int)
    visiveis &= gramado[yi, xi] > 0
    pts_modelo = pts_modelo[visiveis]
    if len(pts_modelo) < 50:
        return H_img_para_campo, float("nan")

    def residuos(params):
        H = homografia_de(params)
        proj = aplicar(np.linalg.inv(H), pts_modelo)
        x = np.clip(proj[:, 0], 0, largura - 1)
        y = np.clip(proj[:, 1], 0, altura - 1)
        # Leitura com interpolação bilinear: resíduo varia suavemente => otimizador funciona melhor
        return cv2.remap(dist, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1),
                         cv2.INTER_LINEAR).ravel()

    # least_squares minimiza a soma dos resíduos²; loss="soft_l1" ignora pontos
    # muito longe (linha escondida por jogador, apagada, fora do gramado).
    res = least_squares(residuos, np.zeros(8), loss="soft_l1", f_scale=escala_robusta, diff_step=1e-3)
    H_novo = homografia_de(res.x)
    erro = float(np.median(residuos(res.x)))
    return H_novo / H_novo[2, 2], erro


# =============================================================================
# 3. Acompanhar a câmera que se move
# =============================================================================


class AcompanhadorCamera:
    """
    Mantém H (imagem -> campo) atualizada enquanto a câmera gira e dá zoom.

    Uma câmera de transmissão fica PARADA num lugar e só gira (pan/tilt) e dá
    zoom. Nesse caso, a relação entre dois frames é uma homografia para TODOS
    os pontos fixos da cena: gramado, placas, arquibancada. Então podemos usar
    qualquer detalhe parado da imagem para medir quanto a câmera se mexeu.

    A cada frame:
      1. Achamos "pontos de interesse" (cantos, texturas) com o detector ORB,
         ignorando jogadores (eles se movem por conta própria).
      2. Casamos com os pontos do frame anterior.
      3. RANSAC estima a homografia de movimento M (frame atual -> anterior),
         descartando casamentos errados.
      4. H_atual = H_anterior @ M  (atual -> anterior -> campo).
      5. Refinamos H_atual pelas linhas do campo, o que impede que pequenos
         erros se acumulem ("drift") ao longo do vídeo.
    """

    def __init__(self, H_inicial: np.ndarray, modelo: ModeloCampo | None = None, refinar_a_cada: int = 1):
        self.H = H_inicial
        self.modelo = modelo or ModeloCampo()
        self.refinar_a_cada = refinar_a_cada
        self.orb = cv2.ORB_create(nfeatures=2000)
        self.casador = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._anterior = None  # (pontos-chave, descritores) do frame anterior
        self._n = 0
        self.ultimo_erro_px = float("nan")
        # Quantos frames seguidos o refinamento falhou (linhas não encaixam).
        # Muitos seguidos = provavelmente a transmissão CORTOU para outra câmera.
        self.frames_sem_encaixe = 0

    def _caracteristicas(self, frame, caixas):
        cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mascara = np.full(cinza.shape, 255, np.uint8)
        for c in caixas or []:  # não queremos pontos em cima dos jogadores
            cv2.rectangle(mascara, (int(c.x1) - 10, int(c.y1) - 10), (int(c.x2) + 10, int(c.y2) + 10), 0, -1)
        return self.orb.detectAndCompute(cinza, mascara)

    def atualizar(self, frame: np.ndarray, caixas: list | None = None) -> np.ndarray:
        kp, desc = self._caracteristicas(frame, caixas)
        if self._anterior is not None and desc is not None:
            kp_ant, desc_ant = self._anterior
            casamentos = self.casador.match(desc, desc_ant)
            if len(casamentos) >= 12:
                atual = np.float32([kp[m.queryIdx].pt for m in casamentos])
                anterior = np.float32([kp_ant[m.trainIdx].pt for m in casamentos])
                M, inliers = cv2.findHomography(atual, anterior, cv2.RANSAC, 3.0)
                if M is not None and inliers.sum() >= 12:
                    self.H = self.H @ M  # atual -> anterior -> campo
                    self.H /= self.H[2, 2]
        if self.refinar_a_cada and self._n % self.refinar_a_cada == 0:
            H_ref, erro = refinar_homografia(self.H, frame, self.modelo, caixas)
            if np.isfinite(erro) and erro < 3.0:  # só aceita se o encaixe ficou bom
                self.H, self.ultimo_erro_px = H_ref, erro
                self.frames_sem_encaixe = 0
            else:
                self.frames_sem_encaixe += 1
        self._anterior = (kp, desc)
        self._n += 1
        return self.H


# =============================================================================
# Utilidades de desenho
# =============================================================================


def desenhar_linhas_campo(frame: np.ndarray, H_img_para_campo: np.ndarray, modelo: ModeloCampo | None = None,
                          cor=(255, 0, 255), espessura: int = 2) -> None:
    """Projeta as linhas do modelo na imagem. Se a homografia está certa, elas
    ficam exatamente em cima das linhas reais: é o melhor teste visual."""
    modelo = modelo or ModeloCampo()
    H_inv = np.linalg.inv(H_img_para_campo)
    for linha in modelo.linhas(passo=0.5):
        pts = aplicar(H_inv, linha)
        ok = np.all(np.isfinite(pts), axis=1) & (np.abs(pts) < 1e5).all(axis=1)
        if ok.sum() >= 2:
            cv2.polylines(frame, [pts[ok].astype(np.int32).reshape(-1, 1, 2)], False, cor, espessura, cv2.LINE_AA)
