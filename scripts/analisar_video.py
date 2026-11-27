"""
Analisa um vídeo de jogo e gera um vídeo anotado com caixas, IDs, rastros,
conexões entre jogadores e o bloco do adversário.

Exemplos:
    uv run python scripts/analisar_video.py data/videos/exemplo_bundesliga.mp4
    uv run python scripts/analisar_video.py meu_jogo.mp4 --adversario 0 --max-frames 250
    uv run python scripts/analisar_video.py meu_jogo.mp4 --ambos
"""

import argparse
from pathlib import Path

from headcoach.vision.pipeline import Opcoes, processar_video


def main() -> None:
    p = argparse.ArgumentParser(description="Detecção e análise tática em vídeo")
    p.add_argument("video", type=Path, help="caminho do vídeo de entrada")
    p.add_argument("--saida", type=Path, help="vídeo de saída (padrão: data/output/<nome>_anotado.mp4)")
    p.add_argument("--adversario", type=int, choices=[0, 1], default=1,
                   help="qual time é o adversário: 0 = camisa mais escura, 1 = mais clara")
    p.add_argument("--max-frames", type=int, help="processa só os N primeiros frames (bom para testar)")
    p.add_argument("--ambos", action="store_true", help="desenha conexões e bloco dos dois times")
    p.add_argument("--sem-conexoes", action="store_true")
    p.add_argument("--sem-bloco", action="store_true")
    p.add_argument("--sem-rastros", action="store_true")
    args = p.parse_args()

    saida = args.saida or Path("data/output") / f"{args.video.stem}_anotado.mp4"
    opcoes = Opcoes(
        time_adversario=args.adversario,
        max_frames=args.max_frames,
        conexoes=not args.sem_conexoes,
        bloco=not args.sem_bloco,
        rastros=not args.sem_rastros,
        analisar_os_dois_times=args.ambos,
    )
    processar_video(args.video, saida, opcoes)


if __name__ == "__main__":
    main()
