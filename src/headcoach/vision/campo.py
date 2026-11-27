"""
Detecção do gramado por cor.

Por que isso importa? O detector de pessoas encontra TODO MUNDO: torcida,
gandulas, seguranças, comissão técnica. Só queremos quem está DENTRO do campo.
A ideia: o campo é a maior região verde da imagem. Se o pé de uma pessoa está
nessa região, ela está em campo.

Usamos o espaço de cor HSV em vez de BGR porque nele a cor fica separada
da iluminação:
  H (Hue/matiz)       = qual é a cor (0-179 no OpenCV; verde fica perto de 35-85)
  S (Saturation)      = quão "viva" é a cor (0 = cinza, 255 = cor pura)
  V (Value/brilho)    = quão clara é (0 = preto, 255 = muito claro)
Assim, a grama na sombra e no sol tem o MESMO H, só muda o V.
"""

import cv2
import numpy as np

# Faixa de verde em HSV. Ajuste se o seu gramado for muito diferente.
# H começa em 36 de propósito: coletes amarelo-neon (seguranças, gandulas)
# ficam em H~29-33 e seriam confundidos com grama se começássemos em 30.
# S mínimo 60 evita tons acinzentados (pista, carpete) com um leve verde.
VERDE_MIN = np.array([36, 60, 40])
VERDE_MAX = np.array([85, 255, 255])


def mascara_verde(frame: np.ndarray) -> np.ndarray:
    """Retorna uma imagem preto/branco: branco (255) onde o pixel é verde."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)  # BGR -> HSV
    return cv2.inRange(hsv, VERDE_MIN, VERDE_MAX)  # 255 se dentro da faixa, 0 se fora


def mascara_campo(frame: np.ndarray) -> np.ndarray:
    """
    Máscara do campo inteiro (incluindo as linhas brancas e os jogadores).

    1. Pega os pixels verdes.
    2. "Fecha" buracos pequenos (linhas brancas, jogadores) com uma operação
       morfológica: dilata (engorda o branco) e depois erode (emagrece).
    3. "Abre" a máscara (erode e depois dilata) para apagar manchinhas verdes
       soltas fora do campo (placas, roupas).
    4. Fica só com a maior região conectada (o gramado) e a preenche por dentro.
    """
    verde = mascara_verde(frame)
    kernel = np.ones((25, 25), np.uint8)  # tamanho do "pincel" da morfologia
    fechada = cv2.morphologyEx(verde, cv2.MORPH_CLOSE, kernel)
    fechada = cv2.morphologyEx(fechada, cv2.MORPH_OPEN, np.ones((31, 31), np.uint8))

    # Contornos = bordas das regiões brancas. Pegamos o de maior área.
    contornos, _ = cv2.findContours(fechada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mascara = np.zeros_like(verde)
    if not contornos:
        return mascara
    maior = max(contornos, key=cv2.contourArea)
    # Desenha o contorno preenchido (FILLED): tudo dentro dele vira branco,
    # inclusive os "buracos" onde estão os jogadores.
    cv2.drawContours(mascara, [maior], -1, 255, thickness=cv2.FILLED)
    return mascara


def esta_no_campo(mascara: np.ndarray, x: float, y: float) -> bool:
    """True se o ponto (x, y) em pixels cai dentro da máscara do campo."""
    altura, largura = mascara.shape
    xi, yi = int(np.clip(x, 0, largura - 1)), int(np.clip(y, 0, altura - 1))
    return mascara[yi, xi] > 0  # atenção: numpy indexa [linha, coluna] = [y, x]
