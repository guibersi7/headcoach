"""
Radar: minimapa do campo visto de cima, desenhado sobre o vídeo.

Como as posições já estão em METROS (graças à homografia), desenhar o radar
é só converter metros -> pixels do minimapa com uma escala fixa.
"""

import cv2
import numpy as np

from headcoach.vision.modelo_campo import ModeloCampo


class Radar:
    def __init__(self, modelo: ModeloCampo | None = None, px_por_metro: float = 5.0, margem: int = 15):
        self.modelo = modelo or ModeloCampo()
        self.escala = px_por_metro
        self.margem = margem
        self.largura = int(self.modelo.comprimento * px_por_metro) + 2 * margem
        self.altura = int(self.modelo.largura * px_por_metro) + 2 * margem
        self._fundo = self._desenhar_fundo()

    def para_px(self, pts_m: np.ndarray) -> np.ndarray:
        """Metros (centro = 0,0; y para cima) -> pixels do radar (origem no canto superior esquerdo; y para baixo)."""
        pts_m = np.asarray(pts_m, float).reshape(-1, 2)
        x = (pts_m[:, 0] + self.modelo.mx) * self.escala + self.margem
        y = (self.modelo.my - pts_m[:, 1]) * self.escala + self.margem  # inverte o y
        return np.column_stack([x, y]).astype(np.int32)

    def _desenhar_fundo(self) -> np.ndarray:
        img = np.zeros((self.altura, self.largura, 3), np.uint8)
        img[:] = (40, 110, 40)  # verde
        for linha in self.modelo.linhas(passo=0.5):
            cv2.polylines(img, [self.para_px(linha).reshape(-1, 1, 2)], False, (230, 230, 230), 1, cv2.LINE_AA)
        return img

    def desenhar(
        self,
        jogadores: list[tuple[int, tuple[float, float], tuple[int, int, int]]],
        blocos: list[tuple[np.ndarray, tuple[int, int, int]]] | None = None,
        rastros: list[tuple[np.ndarray, tuple[int, int, int]]] | None = None,
        area_visivel: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        jogadores: lista de (id, (x_m, y_m), cor)
        blocos: lista de (pontos_m, cor) para desenhar o casco convexo de cada time
        rastros: lista de (pontos_m, cor)
        area_visivel: polígono (em metros) do que a câmera está mostrando
        """
        img = self._fundo.copy()
        if area_visivel is not None:
            camada = img.copy()
            cv2.fillPoly(camada, [self.para_px(area_visivel)], (70, 150, 70))
            cv2.addWeighted(camada, 0.5, img, 0.5, 0, dst=img)
        for pts, cor in blocos or []:
            if len(pts) >= 3:
                casco = cv2.convexHull(self.para_px(pts))
                camada = img.copy()
                cv2.fillPoly(camada, [casco], cor)
                cv2.addWeighted(camada, 0.25, img, 0.75, 0, dst=img)
                cv2.polylines(img, [casco], True, cor, 1, cv2.LINE_AA)
        for pts, cor in rastros or []:
            if len(pts) >= 2:
                cv2.polylines(img, [self.para_px(pts).reshape(-1, 1, 2)], False, cor, 1, cv2.LINE_AA)
        for id_, pos, cor in jogadores:
            x, y = self.para_px(pos)[0]
            cv2.circle(img, (int(x), int(y)), 7, cor, -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), 7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(img, str(id_), (int(x) - 6, int(y) + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
        return img


def colar(frame: np.ndarray, radar_img: np.ndarray, canto: str = "superior_direito", opacidade: float = 0.9) -> None:
    """Cola o radar num canto do frame (in-place)."""
    h, w = radar_img.shape[:2]
    H, W = frame.shape[:2]
    x0 = W - w - 10 if "direito" in canto else 10
    y0 = 10 if "superior" in canto else H - h - 10
    regiao = frame[y0 : y0 + h, x0 : x0 + w]
    cv2.addWeighted(radar_img, opacidade, regiao, 1 - opacidade, 0, dst=regiao)
