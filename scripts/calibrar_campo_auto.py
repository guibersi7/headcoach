"""
Calibração AUTOMÁTICA do campo: encontra a homografia sozinho e salva no
mesmo formato JSON da calibração manual (scripts/calibrar_campo.py).

Uso:
    uv run python scripts/calibrar_campo_auto.py data/videos/meu_jogo.mp4
    uv run python scripts/calibrar_campo_auto.py meu_jogo.mp4 --frame 250 --comprimento 105 --largura 68

Gera também uma imagem de conferência (<saida>.jpg) com as linhas do campo
desenhadas por cima do frame: se estiverem em cima das linhas reais, deu certo.
Se falhar (close em jogador, câmera atrás do gol...), use a calibração manual.
"""

import argparse
import json
from pathlib import Path

import cv2

from headcoach.vision.calibracao_auto import calibrar_automatico, pontos_visiveis
from headcoach.vision.homografia import desenhar_linhas_campo
from headcoach.vision.modelo_campo import ModeloCampo
from headcoach.vision.video import ler_frames


def main():
    p = argparse.ArgumentParser(description="Calibração automática do campo (homografia)")
    p.add_argument("video", type=Path)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--comprimento", type=float, default=105.0)
    p.add_argument("--largura", type=float, default=68.0)
    p.add_argument("--saida", type=Path, help="padrão: calibracoes/<nome do vídeo>.json")
    args = p.parse_args()

    modelo = ModeloCampo(args.comprimento, args.largura)
    frame = next(ler_frames(args.video, inicio=args.frame, maximo=1))
    print("Procurando a câmera que melhor explica o frame (~3 s)...")
    H, info = calibrar_automatico(frame, modelo)
    cam = info["camera"]
    print(f"Câmera estimada: {cam.dist:.0f} m atrás da lateral, {cam.altura:.0f} m de altura, "
          f"giro {cam.pan:.1f}°, inclinação {cam.tilt:.1f}°, campo de visão {cam.fov:.0f}°")
    print(f"Erro das linhas: {info['erro_px']} px | linhas encaixadas: {info['cobertura_linhas']:.0%}")
    if H is None:
        print("Resultado NÃO confiável. Tente outro --frame (plano aberto) ou a calibração manual.")
        return

    saida = args.saida or Path("calibracoes") / f"{args.video.stem}.json"
    saida.parent.mkdir(parents=True, exist_ok=True)
    altura, largura = frame.shape[:2]
    dados = {
        "video": str(args.video),
        "frame": args.frame,
        "campo": {"comprimento": args.comprimento, "largura": args.largura},
        "metodo": "automatico",
        "pontos": pontos_visiveis(H, largura, altura, modelo),
    }
    saida.write_text(json.dumps(dados, indent=2, ensure_ascii=False))
    desenhar_linhas_campo(frame, H, modelo, cor=(255, 0, 255), espessura=2)
    cv2.imwrite(str(saida.with_suffix(".jpg")), frame)
    print(f"Calibração salva em {saida} (confira a imagem {saida.with_suffix('.jpg')})")


if __name__ == "__main__":
    main()
