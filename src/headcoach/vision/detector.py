"""
Detecção de jogadores e bola com YOLO.

O que é o YOLO ("You Only Look Once")?
Uma rede neural convolucional que olha a imagem UMA vez e devolve, de uma só
vez, uma lista de caixas (retângulos), cada uma com:
  - coordenadas (x1, y1) = canto superior esquerdo, (x2, y2) = canto inferior direito
  - classe (pessoa, bola, carro...)
  - confiança (0 a 1: quão certa a rede está)

Usamos um modelo PRÉ-TREINADO no dataset COCO (80 classes do dia a dia, entre
elas "person" e "sports ball"). Treinar uma rede dessas do zero exigiria
centenas de milhares de imagens anotadas e muitas horas de GPU. Por isso a
prática padrão é partir de um modelo pronto e, se preciso, fazer fine-tuning
(retreinar só um pouco) com imagens de futebol. Esse é um passo futuro do projeto.

Todo o resto do pipeline (filtrar quem está em campo, rastrear, separar os
times, desenhar) nós escrevemos à mão nos outros arquivos.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from headcoach.vision.campo import esta_no_campo, mascara_campo

# Índices das classes no dataset COCO
CLASSE_PESSOA = 0
CLASSE_BOLA = 32

PASTA_MODELOS = Path(__file__).resolve().parents[3] / "data" / "models"


@dataclass
class Deteccao:
    """Uma caixa detectada num frame."""

    x1: float
    y1: float
    x2: float
    y2: float
    confianca: float
    classe: int
    # Preenchidos depois, pelo pipeline:
    campo: tuple[float, float] | None = None  # posição do pé em METROS (se houver homografia)
    time_cor: int | None = None  # time sugerido pela cor da camisa NESTE frame
    cor: "np.ndarray | None" = None  # cor mediana da camisa (Lab), usada pelo rastreador

    @property
    def pe(self) -> tuple[float, float]:
        """Ponto no meio da base da caixa: onde o jogador pisa no gramado.
        É esse ponto que representa a posição do jogador no campo."""
        return ((self.x1 + self.x2) / 2, self.y2)

    @property
    def centro(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def largura(self) -> float:
        return self.x2 - self.x1

    @property
    def altura(self) -> float:
        return self.y2 - self.y1


def escolher_dispositivo() -> str:
    """Usa a GPU se existir: 'mps' (Mac Apple Silicon), 'cuda' (NVIDIA) ou 'cpu'."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class DetectorJogadores:
    def __init__(
        self,
        modelo: str = "yolo11s.pt",
        confianca_minima: float = 0.25,
        tamanho_imagem: int = 1280,
    ):
        """
        modelo: pesos do YOLO. 'n' (nano) é o mais rápido, 's' (small) é um bom
                equilíbrio, 'm'/'l'/'x' são mais precisos e mais lentos.
        confianca_minima: descarta caixas com confiança abaixo disso.
        tamanho_imagem: o YOLO redimensiona a imagem antes de processar. Jogadores
                num plano aberto são pequenos, então usar 1280 (em vez do padrão
                640) ajuda a não perdê-los.
        """
        PASTA_MODELOS.mkdir(parents=True, exist_ok=True)
        # Na primeira vez, o ultralytics baixa os pesos automaticamente.
        self.modelo = YOLO(str(PASTA_MODELOS / modelo))
        self.confianca_minima = confianca_minima
        self.tamanho_imagem = tamanho_imagem
        self.dispositivo = escolher_dispositivo()

    def detectar(self, frame: np.ndarray, filtrar_campo: bool = True) -> tuple[list[Deteccao], list[Deteccao]]:
        """
        Roda o YOLO num frame e devolve (pessoas_em_campo, bolas).
        """
        resultado = self.modelo.predict(
            frame,
            conf=self.confianca_minima,
            imgsz=self.tamanho_imagem,
            classes=[CLASSE_PESSOA, CLASSE_BOLA],  # ignora as outras 78 classes
            device=self.dispositivo,
            verbose=False,
        )[0]  # predict aceita várias imagens; pegamos o resultado da primeira

        # resultado.boxes guarda tensores do PyTorch; .cpu().numpy() vira numpy
        caixas = resultado.boxes.xyxy.cpu().numpy()
        confiancas = resultado.boxes.conf.cpu().numpy()
        classes = resultado.boxes.cls.cpu().numpy().astype(int)

        mascara = mascara_campo(frame) if filtrar_campo else None

        pessoas, bolas = [], []
        for (x1, y1, x2, y2), conf, cls in zip(caixas, confiancas, classes):
            d = Deteccao(float(x1), float(y1), float(x2), float(y2), float(conf), int(cls))
            if cls == CLASSE_BOLA:
                bolas.append(d)
            elif mascara is None or esta_no_campo(mascara, *d.pe):
                pessoas.append(d)
        return pessoas, bolas
