"""
Pipeline completo: vídeo de entrada -> vídeo anotado.

    frame ──► detector (YOLO) ──► filtro do campo ──► rastreador (IDs)
                                                      │
                     classificador de times (cor) ◄───┘
                                                      │
                                                      ▼
                                   desenho (caixas, rastros, conexões, bloco)
"""

from dataclasses import dataclass
from pathlib import Path

from headcoach.vision import desenho
from headcoach.vision.detector import DetectorJogadores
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


def processar_video(entrada: str | Path, saida: str | Path, opcoes: Opcoes = Opcoes()) -> ClassificadorTimes:
    entrada, saida = Path(entrada), Path(saida)
    info = info_video(entrada)
    detector = DetectorJogadores()

    print("1/2 Aprendendo as cores dos times...")
    classificador = calibrar_times(entrada, detector, opcoes.frames_calibracao)
    for time, cor in classificador.cores_bgr.items():
        nome = {0: "Time 0 (escuro)", 1: "Time 1 (claro)", OUTROS: "Outros/árbitro"}[time]
        print(f"   {nome}: cor média BGR = {cor}")

    print("2/2 Detectando, rastreando e desenhando...")
    rastreador = Rastreador()
    adv = opcoes.time_adversario
    total = opcoes.max_frames or info["total_frames"]

    with GravadorVideo(saida, info["fps"], info["largura"], info["altura"]) as gravador:
        for n, frame in enumerate(ler_frames(entrada, maximo=opcoes.max_frames)):
            pessoas, bolas = detector.detectar(frame)
            visiveis = rastreador.atualizar(pessoas)

            # Cada frame, a cor da camisa "vota" no time de cada trilha
            for trilha in visiveis:
                time = classificador.classificar(frame, trilha.deteccao)
                if time is not None:
                    trilha.votos_time[time] += 1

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
                prefixo = "ADV" if trilha.time == adv else ("ARB" if trilha.time == OUTROS else "")
                desenho.desenhar_caixa(frame, trilha, cor, f"{prefixo} {trilha.id}".strip())

            desenho.desenhar_bola(frame, bolas)
            desenho.desenhar_painel(
                frame,
                [
                    f"Frame {n + 1}/{total}",
                    f"Adversarios visiveis: {len(adversarios)}",
                    f"Nosso time visivel: {len(nossos)}",
                ],
            )
            gravador.escrever(frame)
            if (n + 1) % 50 == 0:
                print(f"   {n + 1}/{total} frames")

    print(f"Pronto! Vídeo salvo em {saida}")
    return classificador
