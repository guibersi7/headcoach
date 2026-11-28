"""
Pipeline completo: vídeo de entrada -> vídeo anotado (+ posições em metros).

    frame ──► detector (YOLO) ──► filtro do campo ──► rastreador (IDs)
                                                      │
                     classificador de times (cor) ◄───┤
                                                      │
          [com calibração] homografia + câmera ◄──────┤  pixels -> metros
                                                      ▼
                     desenho (caixas, rastros, conexões, bloco, radar)
                                                      ▼
                       CSV com a posição de cada jogador em metros
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from headcoach.vision import desenho
from headcoach.vision.calibracao_auto import calibrar_automatico
from headcoach.vision.campo import mascara_campo
from headcoach.vision.detector import DetectorJogadores
from headcoach.vision.homografia import (AcompanhadorCamera, aplicar, desenhar_linhas_campo, homografia_dlt,
                                         refinar_homografia)
from headcoach.vision.modelo_campo import ModeloCampo
from headcoach.vision.radar import Radar, colar
from headcoach.vision.rastreador import Rastreador
from headcoach.vision.times import OUTROS, ClassificadorTimes, cor_camisa
from headcoach.vision.video import GravadorVideo, info_video, ler_frames


@dataclass
class Opcoes:
    time_adversario: int = 1  # 0 = camisa mais escura, 1 = camisa mais clara
    max_frames: int | None = None  # None = vídeo inteiro
    conexoes: bool = True  # linhas entre companheiros próximos
    bloco: bool = True  # área ocupada pelo time
    rastros: bool = True  # trajetória recente de cada jogador
    analisar_os_dois_times: bool = False  # conexões/bloco também para o nosso time
    frames_calibracao: int = 30  # quantos frames usar para aprender as cores
    calibracao: Path | None = None  # JSON de calibração do campo (ativa a homografia)
    linhas_campo: bool = False  # desenha as linhas do modelo projetadas (para conferir a homografia)
    radar: bool = True  # minimapa (só com calibração)
    campo_auto: bool = False  # calibra o campo sozinho (sem JSON) e recalibra se a câmera cortar


def calibrar_times(video: Path, detector: DetectorJogadores, n_frames: int) -> ClassificadorTimes:
    """Primeira passada: amostra frames espalhados pelo vídeo e aprende as cores dos times."""
    total = info_video(video)["total_frames"]
    passo = max(total // n_frames, 1)  # espalha a amostra pelo vídeo todo
    amostras = []
    for frame in ler_frames(video, passo=passo, maximo=n_frames):
        pessoas, _ = detector.detectar(frame)
        for det in pessoas:
            cor = cor_camisa(frame, det)
            if cor is not None:
                amostras.append(cor)
    classificador = ClassificadorTimes()
    classificador.treinar(amostras)
    return classificador


def carregar_calibracao(caminho: Path, frame: np.ndarray | None = None) -> tuple[np.ndarray, ModeloCampo, int]:
    """
    Lê o JSON gerado por scripts/calibrar_campo.py e devolve
    (H imagem->campo, modelo do campo, frame em que a calibração foi feita).
    Se `frame` for passado, refina H pelas linhas do campo nesse frame.
    """
    dados = json.loads(Path(caminho).read_text())
    modelo = ModeloCampo(**dados.get("campo", {}))
    ref = modelo.pontos_referencia()
    pts_img = np.array([dados["pontos"][k] for k in dados["pontos"]], float)
    pts_campo = np.array([ref[k] for k in dados["pontos"]], float)
    H = homografia_dlt(pts_img, pts_campo)
    if frame is not None:
        H, _ = refinar_homografia(H, frame, modelo)
    return H, modelo, int(dados.get("frame", 0))


def area_visivel(frame: np.ndarray, H: np.ndarray, modelo: ModeloCampo) -> np.ndarray | None:
    """Polígono (em metros) do pedaço do campo que a câmera está mostrando."""
    contornos, _ = cv2.findContours(mascara_campo(frame), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    poligono = cv2.approxPolyDP(max(contornos, key=cv2.contourArea), 15, True).reshape(-1, 2)
    pts = aplicar(H, poligono)
    pts[:, 0] = np.clip(pts[:, 0], -modelo.mx, modelo.mx)
    pts[:, 1] = np.clip(pts[:, 1], -modelo.my, modelo.my)
    return pts


def processar_video(entrada: str | Path, saida: str | Path, opcoes: Opcoes = Opcoes()) -> ClassificadorTimes:
    entrada, saida = Path(entrada), Path(saida)
    info = info_video(entrada)
    fps = info["fps"]
    detector = DetectorJogadores()

    print("1/2 Aprendendo as cores dos times...")
    classificador = calibrar_times(entrada, detector, opcoes.frames_calibracao)
    for time, cor in classificador.cores_bgr.items():
        nome = {0: "Time 0 (escuro)", 1: "Time 1 (claro)", OUTROS: "Outros/árbitro"}[time]
        print(f"   {nome}: cor média BGR = {cor}")

    # --- Homografia (opcional)
    acompanhador, radar, modelo, inicio = None, None, None, 0
    if opcoes.calibracao:
        dados = json.loads(Path(opcoes.calibracao).read_text())
        inicio = int(dados.get("frame", 0))
        primeiro = next(ler_frames(entrada, inicio=inicio, maximo=1))
        H, modelo, _ = carregar_calibracao(opcoes.calibracao, primeiro)
        acompanhador = AcompanhadorCamera(H, modelo)
        radar = Radar(modelo, px_por_metro=4.5) if opcoes.radar else None
        print(f"   Homografia carregada de {opcoes.calibracao} (frame {inicio})")
    elif opcoes.campo_auto:
        # Tenta calibrar no primeiro frame; se não der (ex.: close), tenta 1 s depois, e assim por diante
        modelo = ModeloCampo()
        for k, f in enumerate(ler_frames(entrada, inicio=inicio, passo=int(fps), maximo=20)):
            H, info_cal = calibrar_automatico(f, modelo)
            if H is not None:
                inicio += k * int(fps)
                acompanhador = AcompanhadorCamera(H, modelo)
                radar = Radar(modelo, px_por_metro=4.5) if opcoes.radar else None
                print(f"   Campo calibrado automaticamente no frame {inicio} "
                      f"(erro {info_cal['erro_px']} px, {info_cal['cobertura_linhas']:.0%} das linhas encaixadas)")
                break
        else:
            print("   Não consegui calibrar o campo automaticamente: seguindo sem homografia.")

    print("2/2 Detectando, rastreando e desenhando...")
    rastreador = Rastreador()
    adv = opcoes.time_adversario
    total = opcoes.max_frames or (info["total_frames"] - inicio)
    registros = []  # uma linha por jogador por frame (para o CSV)

    with GravadorVideo(saida, fps, info["largura"], info["altura"]) as gravador:
        for n, frame in enumerate(ler_frames(entrada, inicio=inicio, maximo=opcoes.max_frames)):
            pessoas, bolas = detector.detectar(frame)

            # --- Cor da camisa de cada detecção (o rastreador usa para evitar trocar IDs entre times)
            for det in pessoas:
                det.cor = cor_camisa(frame, det)  # cor (Lab): a "aparência" usada pelo rastreador
                det.time_cor = classificador.classificar_cor(det.cor)

            # --- Pixels -> metros ANTES de rastrear: o rastreador passa a trabalhar no campo real
            H = None
            if acompanhador:
                H = acompanhador.atualizar(frame, pessoas)
                # 1 s sem as linhas encaixarem: a câmera provavelmente cortou. Recalibra do zero.
                if opcoes.campo_auto and acompanhador.frames_sem_encaixe >= int(fps):
                    H_novo, _ = calibrar_automatico(frame, modelo, pessoas)
                    if H_novo is not None:
                        acompanhador.H, H = H_novo, H_novo
                        print(f"   Recalibrado automaticamente no frame {inicio + n}")
                    acompanhador.frames_sem_encaixe = 0
                # Linhas ainda não encaixam (logo após um corte de câmera)? Então as posições
                # em metros deste frame não são confiáveis: não vão para o CSV, radar nem velocidade.
                homografia_ok = acompanhador.frames_sem_encaixe == 0
                if pessoas:
                    for det, (x, y) in zip(pessoas, aplicar(H, np.array([d.pe for d in pessoas]))):
                        det.campo = (float(x), float(y))

            visiveis = rastreador.atualizar(pessoas)

            for trilha in visiveis:
                if trilha.deteccao.time_cor is not None:
                    trilha.votos_time[trilha.deteccao.time_cor] += 1

            if H is not None and not homografia_ok:
                H = None  # daqui para baixo, este frame é tratado como "sem homografia"
            if H is not None:
                for trilha in visiveis:
                    trilha.atualizar_campo(n, *trilha.deteccao.campo)
                    registros.append({"frame": inicio + n, "tempo_s": round((inicio + n) / fps, 3), "id": trilha.id,
                                      "x_m": round(trilha.posicao_campo[0], 2), "y_m": round(trilha.posicao_campo[1], 2),
                                      "x_px": round(trilha.deteccao.pe[0], 1), "y_px": round(trilha.deteccao.pe[1], 1)})
                if opcoes.linhas_campo:
                    desenhar_linhas_campo(frame, H, modelo, cor=(255, 0, 255), espessura=1)

            adversarios = [t for t in visiveis if t.time == adv]
            nossos = [t for t in visiveis if t.time not in (adv, OUTROS, None)]

            # Ordem importa: primeiro o que fica "embaixo" (bloco), depois linhas, depois caixas
            grupos = [(adversarios, desenho.VERMELHO)]
            if opcoes.analisar_os_dois_times:
                grupos.append((nossos, desenho.AZUL))
            for jogadores, cor in grupos:
                if opcoes.bloco:
                    desenho.desenhar_bloco(frame, jogadores, cor)
                if opcoes.conexoes:
                    desenho.desenhar_conexoes(frame, jogadores, cor)

            for trilha in visiveis:
                cor = desenho.cor_do_time(trilha.time, adv)
                if opcoes.rastros:
                    desenho.desenhar_rastro(frame, trilha, cor)
                desenho.desenhar_elipse_pe(frame, trilha, cor)
                prefixo = "ADV " if trilha.time == adv else ("ARB " if trilha.time == OUTROS else "")
                rotulo = f"{prefixo}{trilha.id}"
                vel = trilha.velocidade_kmh(fps) if H is not None else None
                if vel is not None and vel >= 1:
                    rotulo += f" {vel:.0f}km/h"
                desenho.desenhar_caixa(frame, trilha, cor, rotulo)

            desenho.desenhar_bola(frame, bolas)

            painel = [f"Frame {n + 1}/{total}", f"Adversarios visiveis: {len(adversarios)}",
                      f"Nosso time visivel: {len(nossos)}"]
            if H is not None and len(adversarios) >= 3:
                pts = np.array([t.posicao_campo for t in adversarios])
                painel.append(f"Bloco ADV (visivel): {np.ptp(pts[:, 0]):.0f} m x {np.ptp(pts[:, 1]):.0f} m")
            desenho.desenhar_painel(frame, painel)

            if radar is not None and H is not None:
                cor_radar = lambda t: desenho.cor_do_time(t.time, adv)  # noqa: E731
                img_radar = radar.desenhar(
                    jogadores=[(t.id, t.posicao_campo, cor_radar(t)) for t in visiveis],
                    blocos=[(np.array([t.posicao_campo for t in adversarios]).reshape(-1, 2), desenho.VERMELHO)],
                    rastros=[(np.array([(x, y) for _, x, y in t.historico_campo]), cor_radar(t)) for t in visiveis],
                    area_visivel=area_visivel(frame, H, modelo),
                )
                colar(frame, img_radar, "superior_direito")

            gravador.escrever(frame)
            if (n + 1) % 50 == 0:
                print(f"   {n + 1}/{total} frames")

    if registros:
        # Time FINAL de cada ID (voto da maioria no vídeo todo), aplicado a todas as linhas
        todos = {t.id: t for t in rastreador.todas_trilhas}
        nome_time = {adv: "adversario", OUTROS: "outros", None: "desconhecido"}
        df = pd.DataFrame(registros)
        df["time"] = df["id"].map(lambda i: nome_time.get(todos[i].time, "nosso") if i in todos else "desconhecido")
        csv = saida.with_name(saida.stem.replace("_anotado", "") + "_tracking.csv")
        df.to_csv(csv, index=False)
        print(f"Posições em metros salvas em {csv}")

    print(f"Pronto! Vídeo salvo em {saida}")
    return classificador
