"""
Desenho das anotações táticas sobre o vídeo.

Tudo aqui é OpenCV puro. Lembre: cores no OpenCV são (B, G, R), e
coordenadas de pixel são (x, y) com (0, 0) no canto SUPERIOR esquerdo
(y cresce para baixo).
"""

import cv2
import numpy as np

from headcoach.vision.detector import Deteccao
from headcoach.vision.rastreador import Trilha
from headcoach.vision.times import OUTROS

VERMELHO = (40, 40, 230)
AZUL = (230, 140, 30)
CINZA = (160, 160, 160)
AMARELO = (0, 220, 255)
BRANCO = (255, 255, 255)
PRETO = (0, 0, 0)


def cor_do_time(time: int | None, time_adversario: int) -> tuple[int, int, int]:
    """Adversário em vermelho, nosso time em azul, resto em cinza."""
    if time is None or time == OUTROS:
        return CINZA
    return VERMELHO if time == time_adversario else AZUL


def desenhar_caixa(frame: np.ndarray, trilha: Trilha, cor, rotulo: str) -> None:
    d = trilha.deteccao
    p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
    cv2.rectangle(frame, p1, p2, cor, 2)  # 2 = espessura da linha
    # Etiqueta com fundo preenchido (-1 = preencher) para o texto ficar legível
    (tw, th), _ = cv2.getTextSize(rotulo, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(frame, (p1[0], p1[1] - th - 6), (p1[0] + tw + 4, p1[1]), cor, -1)
    cv2.putText(frame, rotulo, (p1[0] + 2, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BRANCO, 1, cv2.LINE_AA)


def desenhar_rastro(frame: np.ndarray, trilha: Trilha, cor) -> None:
    """Linha com as últimas posições do jogador: mostra o MOVIMENTO."""
    pontos = np.array(trilha.historico, dtype=np.int32)
    if len(pontos) >= 2:
        cv2.polylines(frame, [pontos.reshape(-1, 1, 2)], isClosed=False, color=cor, thickness=2, lineType=cv2.LINE_AA)


def desenhar_elipse_pe(frame: np.ndarray, trilha: Trilha, cor) -> None:
    """Elipse no chão, embaixo do jogador (estilo transmissão de TV)."""
    x, y = trilha.deteccao.pe
    largura = int(trilha.deteccao.largura * 0.7)
    cv2.ellipse(frame, (int(x), int(y)), (largura, int(largura * 0.35)), 0, -45, 235, cor, 2, cv2.LINE_AA)


def desenhar_conexoes(frame: np.ndarray, trilhas: list[Trilha], cor, vizinhos: int = 2) -> None:
    """
    Liga cada jogador aos `vizinhos` companheiros mais próximos.

    Isso desenha a "estrutura" do time: onde os jogadores estão próximos
    (apoio, linhas de passe curtas) e onde há buracos entre eles.
    """
    if len(trilhas) < 2:
        return
    pes = np.array([t.deteccao.pe for t in trilhas])  # matriz (N, 2)
    # Distância de todos para todos de uma vez (broadcasting do numpy):
    # pes[:, None, :] tem formato (N,1,2) e pes[None, :, :] tem (1,N,2);
    # a subtração vira (N,N,2) = diferença entre cada par de jogadores.
    dist = np.linalg.norm(pes[:, None, :] - pes[None, :, :], axis=2)
    np.fill_diagonal(dist, np.inf)  # ninguém se conecta consigo mesmo

    ja_desenhadas = set()
    for i in range(len(pes)):
        for j in np.argsort(dist[i])[:vizinhos]:  # índices dos mais próximos
            par = tuple(sorted((i, int(j))))
            if par in ja_desenhadas:
                continue
            ja_desenhadas.add(par)
            p1 = tuple(int(v) for v in pes[i])
            p2 = tuple(int(v) for v in pes[j])
            cv2.line(frame, p1, p2, cor, 1, cv2.LINE_AA)


def desenhar_bloco(frame: np.ndarray, trilhas: list[Trilha], cor, opacidade: float = 0.18) -> None:
    """
    Área ocupada pelo time (casco convexo dos pés de todos os jogadores).

    Mostra o tamanho do bloco: bloco pequeno = time compacto; bloco esticado
    = espaços entre as linhas. Desenhamos numa cópia e misturamos com o
    original para ficar semitransparente.
    """
    if len(trilhas) < 3:
        return
    pes = np.array([t.deteccao.pe for t in trilhas], dtype=np.int32)
    casco = cv2.convexHull(pes)
    camada = frame.copy()
    cv2.fillPoly(camada, [casco], cor)
    cv2.addWeighted(camada, opacidade, frame, 1 - opacidade, 0, dst=frame)  # mistura in-place
    cv2.polylines(frame, [casco], True, cor, 2, cv2.LINE_AA)


def desenhar_bola(frame: np.ndarray, bolas: list[Deteccao]) -> None:
    if not bolas:
        return
    b = max(bolas, key=lambda d: d.confianca)  # fica com a mais confiável
    cx, cy = (int(v) for v in b.centro)
    # Triângulo apontando para a bola, acima dela
    pts = np.array([[cx, cy - 12], [cx - 9, cy - 28], [cx + 9, cy - 28]], dtype=np.int32)
    cv2.fillPoly(frame, [pts], AMARELO)
    cv2.polylines(frame, [pts], True, PRETO, 1, cv2.LINE_AA)


def desenhar_painel(frame: np.ndarray, linhas: list[str]) -> None:
    """Caixa de texto no canto superior esquerdo."""
    altura = 24 * len(linhas) + 12
    camada = frame.copy()
    cv2.rectangle(camada, (10, 10), (420, 10 + altura), PRETO, -1)
    cv2.addWeighted(camada, 0.6, frame, 0.4, 0, dst=frame)
    for k, texto in enumerate(linhas):
        cv2.putText(frame, texto, (20, 36 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BRANCO, 1, cv2.LINE_AA)
