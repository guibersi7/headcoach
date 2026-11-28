"""
Calibração AUTOMÁTICA do campo, sem cliques e sem rede neural.

A IDEIA: "análise por síntese"
Em vez de procurar pontos do campo na imagem, fazemos o contrário:
  1. Imaginamos uma câmera (onde está, para onde aponta, quanto zoom).
  2. DESENHAMOS como o campo apareceria nessa câmera.
  3. Comparamos o desenho com a imagem real: o gramado coincide? as linhas
     brancas coincidem?
  4. Testamos milhares de câmeras e ficamos com a que mais se parece com o frame.
  5. Ajuste fino: otimização local + o refinamento pelas linhas (homografia.py).

O MODELO DE CÂMERA (pinhole)
Uma câmera de transmissão fica num ponto fixo C = (x0, y0, z0) do estádio:
atrás da lateral de baixo (y0 < -34), a uma altura z0. Ela gira (pan),
inclina para baixo (tilt) e dá zoom (distância focal f, em pixels).

Um ponto P do mundo vira pixel assim:
    p_cam = R @ (P - C)          # coordenadas no referencial da câmera
    u = f * p_cam.x / p_cam.z + cx    v = f * p_cam.y / p_cam.z + cy
Para pontos no CHÃO (Z = 0), isso é exatamente uma homografia:
    H_campo->imagem = K @ [r1  r2  -R@C]
onde r1, r2 são as duas primeiras colunas de R e K = [[f,0,cx],[0,f,cy],[0,0,1]].
Ou seja: 6 números de câmera definem a homografia inteira.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize

from headcoach.vision.campo import mascara_campo
from headcoach.vision.homografia import aplicar, mascara_linhas, refinar_homografia
from headcoach.vision.modelo_campo import ModeloCampo

ESCALA_BUSCA = 0.25  # buscamos numa imagem 4x menor (16x menos pixels): muito mais rápido
MIN_PONTOS = 150  # ~150 m de linhas pintadas: o que uma câmera de transmissão costuma mostrar


@dataclass
class Camera:
    x0: float  # posição ao longo do comprimento (0 = alinhada com o meio-campo)
    dist: float  # distância ATRÁS da lateral de baixo (m)
    altura: float  # altura (m)
    pan: float  # giro horizontal (graus); 0 = olhando para o outro lado do campo, + = para a direita
    tilt: float  # inclinação para baixo (graus)
    fov: float  # campo de visão horizontal (graus): pequeno = muito zoom

    def vetor(self) -> np.ndarray:
        return np.array([self.x0, self.dist, self.altura, self.pan, self.tilt, self.fov])


def homografia_da_camera(cam: Camera, largura: int, altura: int, modelo: ModeloCampo) -> np.ndarray:
    """H (campo -> imagem) para uma câmera, numa imagem de largura x altura pixels."""
    C = np.array([cam.x0, -modelo.my - cam.dist, cam.altura])
    p, t = np.radians(cam.pan), np.radians(cam.tilt)
    frente = np.array([np.sin(p) * np.cos(t), np.cos(p) * np.cos(t), -np.sin(t)])  # para onde a câmera olha
    direita = np.cross(frente, [0, 0, 1])
    direita /= np.linalg.norm(direita)
    baixo = np.cross(frente, direita)  # eixo y da imagem aponta para baixo
    R = np.vstack([direita, baixo, frente])  # mundo -> câmera
    f = (largura / 2) / np.tan(np.radians(cam.fov) / 2)
    K = np.array([[f, 0, largura / 2], [0, f, altura / 2], [0, 0, 1]])
    return K @ np.column_stack([R[:, 0], R[:, 1], -R @ C])


class _Pontuador:
    """Mede o quanto o campo desenhado por uma câmera "bate" com o frame."""

    def __init__(self, frame: np.ndarray, modelo: ModeloCampo, caixas=None):
        pequeno = cv2.resize(frame, None, fx=ESCALA_BUSCA, fy=ESCALA_BUSCA, interpolation=cv2.INTER_AREA)
        self.altura, self.largura = pequeno.shape[:2]
        self.modelo = modelo
        # 1) gramado: queremos que o retângulo do campo projetado coincida com ele
        self.gramado = mascara_campo(pequeno) > 0
        # 2) linhas brancas (detectadas na resolução cheia, depois reduzidas)
        linhas = mascara_linhas(frame, caixas)
        linhas = cv2.resize(linhas, (self.largura, self.altura), interpolation=cv2.INTER_AREA) > 0
        self.dist = cv2.distanceTransform((~linhas).astype(np.uint8) * 255, cv2.DIST_L2, 3)
        self.pts_linhas = np.vstack(modelo.linhas(passo=1.0))
        self.contorno = np.array([[-modelo.mx, -modelo.my], [modelo.mx, -modelo.my],
                                  [modelo.mx, modelo.my], [-modelo.mx, modelo.my]])

    def __call__(self, cam: Camera) -> float:
        H = homografia_da_camera(cam, self.largura, self.altura, self.modelo)
        # --- Parte 1: sobreposição (IoU) entre o campo projetado e o gramado
        # Pontos atrás da câmera dão w < 0: câmera impossível
        homog = np.column_stack([self.contorno, np.ones(4)]) @ H.T
        if np.any(homog[:, 2] <= 0):
            return 0.0
        poligono = (homog[:, :2] / homog[:, 2:3]).astype(np.int32)
        if np.abs(poligono).max() > 1e5:
            return 0.0
        projetado = np.zeros((self.altura, self.largura), np.uint8)
        cv2.fillPoly(projetado, [poligono], 1)
        projetado = projetado > 0
        uniao = (projetado | self.gramado).sum()
        iou = (projetado & self.gramado).sum() / max(uniao, 1)

        # --- Parte 2: as linhas do modelo caem em cima das linhas brancas?
        homog = np.column_stack([self.pts_linhas, np.ones(len(self.pts_linhas))]) @ H.T
        frente = homog[:, 2] > 0
        uv = homog[frente, :2] / homog[frente, 2:3]
        dentro = (uv[:, 0] >= 0) & (uv[:, 0] < self.largura - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < self.altura - 1)
        if dentro.sum() < 20:
            return iou * 0.5
        d = self.dist[uv[dentro, 1].astype(int), uv[dentro, 0].astype(int)]
        acertos = np.exp(-(d**2) / (2 * 1.5**2))  # 1 se em cima da linha, ~0 se longe
        # Dividimos por pelo menos MIN_PONTOS (e não só pelos visíveis): senão uma
        # câmera com zoom absurdo, que mostra 20 pontos por acaso alinhados,
        # ganharia nota máxima. Assim, explicar MUITAS linhas vale mais.
        linhas = float(acertos.sum() / max(len(acertos), MIN_PONTOS))
        return iou + linhas


def _grade() -> list[Camera]:
    """Câmeras candidatas para a busca grossa."""
    cams = []
    for dist in (15, 30, 50):
        for altura in (12, 22, 35):
            for fov in (65, 50, 38, 28, 20, 14):
                for pan in range(-60, 61, 4):
                    for tilt in range(6, 40, 3):
                        cams.append(Camera(0.0, dist, altura, pan, tilt, fov))
    return cams


def calibrar_automatico(frame: np.ndarray, modelo: ModeloCampo | None = None, caixas=None,
                        n_melhores: int = 8, verbose: bool = False) -> tuple[np.ndarray | None, dict]:
    """
    Encontra a homografia (imagem -> campo) de um frame sem nenhum clique.

    Retorna (H, info). H é None se a confiança for baixa (ex.: close em um
    jogador, quase sem linhas visíveis); nesse caso use a calibração manual.
    """
    modelo = modelo or ModeloCampo()
    altura, largura = frame.shape[:2]
    pontuar = _Pontuador(frame, modelo, caixas)

    # --- 1. Busca grossa: ~20 mil câmeras
    candidatos = _grade()
    notas = np.array([pontuar(c) for c in candidatos])
    melhores = [candidatos[i] for i in np.argsort(-notas)[:n_melhores]]
    if verbose:
        print(f"busca grossa: {len(candidatos)} câmeras, melhor nota {notas.max():.3f}")

    # --- 2. Ajuste fino de cada candidata (Nelder-Mead: otimizador que não precisa de derivadas)
    # O "simplex inicial" diz o tamanho dos primeiros passos de cada parâmetro.
    # Precisa ser escolhido à mão: o padrão do scipy é 5% do valor, que dá
    # passo ZERO para x0 = 0 (e o otimizador nunca moveria a câmera de lado).
    passos = np.array([6.0, 6.0, 4.0, 3.0, 2.0, 4.0])  # x0, dist, altura, pan, tilt, fov
    resultados = []
    for cam in melhores:
        v0 = cam.vetor()
        simplex = np.vstack([v0] + [v0 + np.eye(6)[i] * passos[i] for i in range(6)])
        res = minimize(lambda v: -pontuar(Camera(*v)), v0, method="Nelder-Mead",
                       options={"maxiter": 600, "xatol": 0.01, "fatol": 1e-4, "initial_simplex": simplex})
        resultados.append((-res.fun, Camera(*res.x)))
    nota, cam = max(resultados, key=lambda r: r[0])

    # --- 3. Converte para H na resolução cheia e refina pelas linhas
    H_campo_img = homografia_da_camera(cam, largura, altura, modelo)
    H = np.linalg.inv(H_campo_img)
    H /= H[2, 2]
    H_ref, erro_px = refinar_homografia(H, frame, modelo, caixas)

    # --- 4. Conferência: que fração das linhas visíveis ficou em cima de linha branca?
    cobertura = _cobertura_linhas(H_ref, frame, modelo, caixas)
    info = {"nota": round(float(nota), 3), "erro_px": round(float(erro_px), 2),
            "cobertura_linhas": round(cobertura, 3), "camera": cam}
    confiavel = np.isfinite(erro_px) and erro_px < 2.0 and cobertura > 0.5
    if verbose:
        print("resultado:", info, "confiável" if confiavel else "NÃO confiável")
    return (H_ref if confiavel else None), info


def _cobertura_linhas(H: np.ndarray, frame: np.ndarray, modelo: ModeloCampo, caixas=None, tolerancia_px: float = 3.0) -> float:
    """Fração dos pontos das linhas do modelo (visíveis no gramado) que caem a até `tolerancia_px` de uma linha branca."""
    altura, largura = frame.shape[:2]
    dist = cv2.distanceTransform(255 - mascara_linhas(frame, caixas), cv2.DIST_L2, 5)
    gramado = cv2.erode(mascara_campo(frame), np.ones((15, 15), np.uint8)) > 0
    uv = aplicar(np.linalg.inv(H), np.vstack(modelo.linhas(passo=0.5)))
    ok = np.all(np.isfinite(uv), axis=1)
    uv = uv[ok]
    dentro = (uv[:, 0] >= 0) & (uv[:, 0] < largura) & (uv[:, 1] >= 0) & (uv[:, 1] < altura)
    uv = uv[dentro].astype(int)
    uv = uv[gramado[uv[:, 1], uv[:, 0]]]  # só onde há gramado (linha atrás de jogador/placa não conta)
    if len(uv) < 50:
        return 0.0
    return float((dist[uv[:, 1], uv[:, 0]] <= tolerancia_px).mean())


def pontos_visiveis(H_img_para_campo: np.ndarray, largura: int, altura: int, modelo: ModeloCampo | None = None,
                    margem: int = 5) -> dict[str, list[float]]:
    """
    Converte uma homografia de volta em "pontos clicados": projeta os pontos de
    referência do campo na imagem e devolve os que caem dentro dela. Assim a
    calibração automática pode ser salva no MESMO formato JSON da manual
    (e conferida/corrigida com scripts/calibrar_campo.py se preciso).
    """
    modelo = modelo or ModeloCampo()
    ref = modelo.pontos_referencia()
    nomes = list(ref)
    uv = aplicar(np.linalg.inv(H_img_para_campo), np.array([ref[n] for n in nomes]))
    return {n: [round(float(u), 1), round(float(v), 1)] for n, (u, v) in zip(nomes, uv)
            if np.isfinite(u) and margem <= u < largura - margem and margem <= v < altura - margem}
