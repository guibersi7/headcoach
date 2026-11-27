"""
Modelo geométrico do campo de futebol, em METROS.

Sistema de coordenadas (o mesmo das Fases 2 e 4):
  - origem (0, 0) no centro do campo
  - x ao longo do comprimento: -52,5 (gol da ESQUERDA da imagem) a +52,5 (gol da direita)
  - y ao longo da largura: -34 (lateral PERTO da câmera) a +34 (lateral do outro lado)

As medidas oficiais (regra 1 da IFAB) estão abaixo. O comprimento e a largura
variam de estádio para estádio (100–110 m x 64–75 m); as áreas e o círculo são fixos.
"""

from dataclasses import dataclass

import numpy as np

RAIO_CIRCULO = 9.15
AREA_PROFUNDIDADE, AREA_MEIA_LARGURA = 16.5, 20.16  # grande área
PEQ_AREA_PROFUNDIDADE, PEQ_AREA_MEIA_LARGURA = 5.5, 9.16  # pequena área
DIST_PENALTI = 11.0


@dataclass
class ModeloCampo:
    comprimento: float = 105.0
    largura: float = 68.0

    @property
    def mx(self) -> float:  # metade do comprimento
        return self.comprimento / 2

    @property
    def my(self) -> float:  # metade da largura
        return self.largura / 2

    def pontos_referencia(self) -> dict[str, tuple[float, float]]:
        """
        Pontos com nome que dá para reconhecer no vídeo (cruzamentos de linhas).
        São eles que você clica na calibração.
        """
        mx, my = self.mx, self.my
        p = {
            "meio_topo": (0, my),
            "meio_baixo": (0, -my),
            "centro": (0, 0),
            "circulo_topo": (0, RAIO_CIRCULO),
            "circulo_baixo": (0, -RAIO_CIRCULO),
            "circulo_esq": (-RAIO_CIRCULO, 0),
            "circulo_dir": (RAIO_CIRCULO, 0),
        }
        # Meia-lua: onde o arco do pênalti encontra a linha da grande área
        y_meia_lua = float(np.sqrt(RAIO_CIRCULO**2 - (AREA_PROFUNDIDADE - DIST_PENALTI) ** 2))
        for lado, s in [("esq", -1), ("dir", 1)]:
            fundo = s * mx  # linha de fundo
            frente_area = s * (mx - AREA_PROFUNDIDADE)
            frente_peq = s * (mx - PEQ_AREA_PROFUNDIDADE)
            p |= {
                f"escanteio_{lado}_topo": (fundo, my),
                f"escanteio_{lado}_baixo": (fundo, -my),
                f"area_{lado}_fundo_topo": (fundo, AREA_MEIA_LARGURA),
                f"area_{lado}_fundo_baixo": (fundo, -AREA_MEIA_LARGURA),
                f"area_{lado}_frente_topo": (frente_area, AREA_MEIA_LARGURA),
                f"area_{lado}_frente_baixo": (frente_area, -AREA_MEIA_LARGURA),
                f"peq_area_{lado}_fundo_topo": (fundo, PEQ_AREA_MEIA_LARGURA),
                f"peq_area_{lado}_fundo_baixo": (fundo, -PEQ_AREA_MEIA_LARGURA),
                f"peq_area_{lado}_frente_topo": (frente_peq, PEQ_AREA_MEIA_LARGURA),
                f"peq_area_{lado}_frente_baixo": (frente_peq, -PEQ_AREA_MEIA_LARGURA),
                f"penalti_{lado}": (s * (mx - DIST_PENALTI), 0),
                f"meia_lua_{lado}_topo": (frente_area, y_meia_lua),
                f"meia_lua_{lado}_baixo": (frente_area, -y_meia_lua),
            }
        return {k: (float(x), float(y)) for k, (x, y) in p.items()}

    def linhas(self, passo: float = 0.5) -> list[np.ndarray]:
        """
        Todas as linhas pintadas do campo, cada uma como uma sequência de pontos
        (N, 2) a cada `passo` metros. Usado para desenhar o campo e para o
        refinamento automático da homografia.
        """
        mx, my = self.mx, self.my

        def segmento(a, b):
            a, b = np.array(a, float), np.array(b, float)
            n = max(int(np.linalg.norm(b - a) / passo), 2)
            t = np.linspace(0, 1, n)[:, None]
            return a + t * (b - a)  # interpolação linear entre a e b

        def arco(cx, cy, r, ang_ini, ang_fim):
            n = max(int(r * abs(ang_fim - ang_ini) / passo), 8)
            ang = np.linspace(ang_ini, ang_fim, n)
            return np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)])

        linhas = [
            segmento((-mx, my), (mx, my)),  # lateral de cima
            segmento((-mx, -my), (mx, -my)),  # lateral de baixo
            segmento((-mx, -my), (-mx, my)),  # linha de fundo esquerda
            segmento((mx, -my), (mx, my)),  # linha de fundo direita
            segmento((0, -my), (0, my)),  # linha do meio
            arco(0, 0, RAIO_CIRCULO, 0, 2 * np.pi),  # círculo central
        ]
        # ângulo em que o arco do pênalti cruza a linha da grande área
        a = np.arccos((AREA_PROFUNDIDADE - DIST_PENALTI) / RAIO_CIRCULO)
        for s in (-1, 1):
            fundo = s * mx
            fa, fp = s * (mx - AREA_PROFUNDIDADE), s * (mx - PEQ_AREA_PROFUNDIDADE)
            linhas += [
                segmento((fundo, AREA_MEIA_LARGURA), (fa, AREA_MEIA_LARGURA)),
                segmento((fa, AREA_MEIA_LARGURA), (fa, -AREA_MEIA_LARGURA)),
                segmento((fa, -AREA_MEIA_LARGURA), (fundo, -AREA_MEIA_LARGURA)),
                segmento((fundo, PEQ_AREA_MEIA_LARGURA), (fp, PEQ_AREA_MEIA_LARGURA)),
                segmento((fp, PEQ_AREA_MEIA_LARGURA), (fp, -PEQ_AREA_MEIA_LARGURA)),
                segmento((fp, -PEQ_AREA_MEIA_LARGURA), (fundo, -PEQ_AREA_MEIA_LARGURA)),
            ]
            # meia-lua: só a parte do arco que fica FORA da grande área
            centro = s * (mx - DIST_PENALTI)
            if s < 0:
                linhas.append(arco(centro, 0, RAIO_CIRCULO, -a, a))
            else:
                linhas.append(arco(centro, 0, RAIO_CIRCULO, np.pi - a, np.pi + a))
        return linhas
