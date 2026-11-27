"""
Separação dos jogadores por time usando a cor da camisa.

Ninguém diz ao computador "o time da casa usa branco". Ele descobre sozinho
com APRENDIZADO NÃO SUPERVISIONADO (clustering):

  1. Para cada jogador detectado, recortamos a região do tronco (a camisa).
  2. Jogamos fora os pixels verdes (grama que aparece no recorte).
  3. Calculamos a cor "típica" (mediana) dos pixels que sobraram.
  4. Juntamos as cores de muitos jogadores de vários frames e rodamos o
     K-Means, que agrupa pontos parecidos em K grupos.

Usamos K=4: os dois grupos MAIORES são os times; os menores ficam como
"outros" (árbitros de amarelo, comissão de preto, etc.). Com K=3, o árbitro
amarelo acabava "puxado" para o time de camisa vermelha.
Goleiros usam cor diferente e, por enquanto, podem cair em "outros" ou no
grupo de cor mais próximo: é uma limitação conhecida.

Damos METADE do peso ao L (brilho) no agrupamento. Motivo: o que distingue o
amarelo do árbitro do branco de um time é a TONALIDADE (canal b: azul<->amarelo),
não o brilho, que os dois têm alto. Com peso total no L, o árbitro caía no grupo
do time de branco. Isso também deixa a separação menos sensível a sombras.

Por que o espaço de cor Lab? Nele, a distância numérica entre duas cores é
parecida com a diferença que o olho humano percebe. No BGR, dois tons que
parecem iguais podem estar "longe" numericamente. Isso ajuda o K-Means.
"""

import cv2
import numpy as np
from sklearn.cluster import KMeans

from headcoach.vision.campo import mascara_verde
from headcoach.vision.detector import Deteccao

OUTROS = -1  # rótulo para árbitros / não classificados
PESOS_LAB = np.array([0.5, 1.0, 1.0], dtype=np.float32)  # peso de L, a, b no agrupamento


def cor_camisa(frame: np.ndarray, det: Deteccao) -> np.ndarray | None:
    """Cor mediana (em Lab) do tronco do jogador, ou None se não der para medir."""
    # Recorte do tronco: de 15% a 50% da altura e o meio da largura (evita braços e fundo)
    x1 = int(det.x1 + det.largura * 0.25)
    x2 = int(det.x2 - det.largura * 0.25)
    y1 = int(det.y1 + det.altura * 0.15)
    y2 = int(det.y1 + det.altura * 0.50)
    recorte = frame[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0)]  # numpy: [linhas, colunas]
    if recorte.size == 0:
        return None

    nao_verde = mascara_verde(recorte) == 0  # True onde NÃO é grama
    if nao_verde.sum() < 10:  # quase só grama: recorte ruim
        return None

    lab = cv2.cvtColor(recorte, cv2.COLOR_BGR2LAB)
    pixels = lab[nao_verde]  # lista (N, 3) só com os pixels da camisa
    return np.median(pixels, axis=0)  # mediana é mais robusta que média a pixels estranhos


class ClassificadorTimes:
    def __init__(self):
        self.kmeans: KMeans | None = None
        self.mapa_cluster_para_time: dict[int, int] = {}
        self.cores_bgr: dict[int, tuple[int, int, int]] = {}  # cor média de cada time, para desenhar

    @property
    def treinado(self) -> bool:
        return self.kmeans is not None

    def treinar(self, amostras: list[np.ndarray]) -> None:
        """Recebe cores de camisa (Lab) de muitos jogadores e aprende os grupos."""
        X = np.array(amostras, dtype=np.float32) * PESOS_LAB
        self.kmeans = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)

        # Quantos jogadores caíram em cada grupo?
        rotulos, contagens = np.unique(self.kmeans.labels_, return_counts=True)
        ordem = rotulos[np.argsort(-contagens)]  # do maior grupo para o menor
        times, outros = ordem[:2], ordem[2:]

        # Para o resultado ser sempre igual: time 0 = camisa mais ESCURA (menor L)
        centros = self.kmeans.cluster_centers_ / PESOS_LAB  # volta para Lab "normal"
        times = sorted(times, key=lambda c: centros[c][0])
        self.mapa_cluster_para_time = {int(times[0]): 0, int(times[1]): 1}
        for c in outros:
            self.mapa_cluster_para_time[int(c)] = OUTROS

        for c, time in self.mapa_cluster_para_time.items():
            lab = np.uint8([[centros[c]]])
            self.cores_bgr[time] = tuple(int(v) for v in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0])

    def classificar(self, frame: np.ndarray, det: Deteccao) -> int | None:
        """Devolve 0, 1, OUTROS, ou None se não conseguiu medir a cor."""
        return self.classificar_cor(cor_camisa(frame, det))

    def classificar_cor(self, cor: np.ndarray | None) -> int | None:
        """Mesmo que `classificar`, mas a partir de uma cor (Lab) já medida."""
        if cor is None or self.kmeans is None:
            return None
        cluster = int(self.kmeans.predict((cor.reshape(1, -1) * PESOS_LAB).astype(np.float32))[0])
        return self.mapa_cluster_para_time[cluster]
