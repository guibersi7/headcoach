"""
Leitura e escrita de vídeo com OpenCV.

Um vídeo é só uma sequência de imagens (frames). Um vídeo de 25 fps tem
25 imagens por segundo. Cada imagem é uma matriz numpy de formato
(altura, largura, 3): para cada pixel, 3 números de 0 a 255 com as cores
na ordem B, G, R (o OpenCV usa BGR, não RGB, por motivos históricos).
"""

from collections.abc import Iterator
from pathlib import Path

import cv2  # OpenCV: biblioteca clássica de visão computacional
import numpy as np


def info_video(caminho: str | Path) -> dict:
    """Retorna largura, altura, fps e número de frames de um vídeo."""
    cap = cv2.VideoCapture(str(caminho))  # abre o arquivo de vídeo
    if not cap.isOpened():
        raise FileNotFoundError(f"Não consegui abrir o vídeo: {caminho}")
    info = {
        "largura": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "altura": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()  # sempre fechar o arquivo no final
    return info


def ler_frames(
    caminho: str | Path, inicio: int = 0, maximo: int | None = None, passo: int = 1
) -> Iterator[np.ndarray]:
    """
    Gera os frames do vídeo um de cada vez (um "gerador" em Python).

    Usar um gerador em vez de uma lista evita carregar o vídeo inteiro na
    memória: 30s de vídeo Full HD seriam ~4,6 GB de pixels!

    inicio: índice do primeiro frame
    maximo: quantos frames devolver no máximo (None = até o fim)
    passo:  pular frames (passo=2 pega 1 a cada 2, por exemplo)
    """
    cap = cv2.VideoCapture(str(caminho))
    cap.set(cv2.CAP_PROP_POS_FRAMES, inicio)  # pula direto para o frame inicial
    entregues = 0
    indice = 0
    while True:
        ok, frame = cap.read()  # ok=False quando o vídeo acaba
        if not ok:
            break
        if indice % passo == 0:
            yield frame  # "yield" devolve o frame e pausa a função aqui
            entregues += 1
            if maximo is not None and entregues >= maximo:
                break
        indice += 1
    cap.release()


class GravadorVideo:
    """Escreve frames num arquivo .mp4. Use com `with GravadorVideo(...) as g:`."""

    def __init__(self, caminho: str | Path, fps: float, largura: int, altura: int):
        Path(caminho).parent.mkdir(parents=True, exist_ok=True)
        # "mp4v" é o codec (o "formato de compressão") do arquivo de saída
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(caminho), fourcc, fps, (largura, altura))

    def escrever(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._writer.release()  # finaliza o arquivo (sem isso o mp4 fica corrompido)
