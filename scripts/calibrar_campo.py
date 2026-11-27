"""
Calibração do campo: você clica em pontos conhecidos do campo num frame do
vídeo e o script calcula a homografia (pixels -> metros).

Uso:
    uv run python scripts/calibrar_campo.py data/videos/meu_jogo.mp4
    uv run python scripts/calibrar_campo.py meu_jogo.mp4 --frame 0 --comprimento 105 --largura 68

Controles (com a janela do vídeo em foco):
    clique esquerdo   marca o ponto pedido (destacado em amarelo no mini-campo à direita)
    n                 pula o ponto atual (não está visível)
    b                 volta / desfaz o último ponto
    f                 finaliza (precisa de 4+ pontos, e NÃO podem estar todos na mesma linha)
    q                 sai sem salvar

Depois de finalizar, as linhas do campo aparecem projetadas sobre a imagem:
    s  salva    |    r  recomeça

Dica: quanto mais espalhados os pontos (perto E longe da câmera, esquerda E
direita), melhor. O refinamento automático corrige cliques imprecisos de
alguns pixels.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from headcoach.vision.homografia import desenhar_linhas_campo, homografia_dlt, refinar_homografia
from headcoach.vision.modelo_campo import ModeloCampo
from headcoach.vision.radar import Radar
from headcoach.vision.video import ler_frames

# Ordem em que os pontos são pedidos: os mais fáceis de achar primeiro
ORDEM = [
    "meio_topo", "circulo_topo", "centro", "circulo_baixo", "meio_baixo", "circulo_esq", "circulo_dir",
    "area_esq_frente_topo", "area_esq_frente_baixo", "meia_lua_esq_topo", "meia_lua_esq_baixo",
    "area_esq_fundo_topo", "area_esq_fundo_baixo", "peq_area_esq_frente_topo", "peq_area_esq_frente_baixo",
    "penalti_esq", "escanteio_esq_topo", "escanteio_esq_baixo",
    "area_dir_frente_topo", "area_dir_frente_baixo", "meia_lua_dir_topo", "meia_lua_dir_baixo",
    "area_dir_fundo_topo", "area_dir_fundo_baixo", "peq_area_dir_frente_topo", "peq_area_dir_frente_baixo",
    "penalti_dir", "escanteio_dir_topo", "escanteio_dir_baixo",
]
LARGURA_TELA = 1400  # largura em que o frame é mostrado (o clique é convertido de volta para o tamanho real)


def montar_tela(frame, escala, modelo, radar, pontos, indice):
    """Frame reduzido + mini-campo com o ponto pedido em destaque."""
    img = cv2.resize(frame, None, fx=escala, fy=escala)
    for nome, (x, y) in pontos.items():
        p = (int(x * escala), int(y * escala))
        cv2.circle(img, p, 5, (0, 255, 255), -1)
        cv2.putText(img, nome, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)

    ref = modelo.pontos_referencia()
    painel = radar.desenhar(jogadores=[])
    for nome, pos in ref.items():
        cor = (0, 200, 0) if nome in pontos else (200, 200, 200)
        cv2.circle(painel, tuple(radar.para_px(pos)[0]), 3, cor, -1)
    if indice < len(ORDEM):
        atual = ORDEM[indice]
        cv2.circle(painel, tuple(radar.para_px(ref[atual])[0]), 9, (0, 255, 255), 2)
        texto = f"Clique: {atual}   (n = pular, b = voltar, f = finalizar, q = sair)"
    else:
        texto = "Todos os pontos percorridos. Pressione f para finalizar."
    texto2 = f"Pontos marcados: {len(pontos)} (minimo 4)"

    # empilha: imagem em cima, painel + instruções embaixo
    base = np.zeros((painel.shape[0], img.shape[1], 3), np.uint8)
    base[:, : painel.shape[1]] = painel
    cv2.putText(base, texto, (painel.shape[1] + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(base, texto2, (painel.shape[1] + 20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([img, base])


def calcular(frame, pontos, modelo):
    ref = modelo.pontos_referencia()
    nomes = list(pontos)
    pts_img = np.array([pontos[n] for n in nomes], float)
    pts_campo = np.array([ref[n] for n in nomes], float)
    H = homografia_dlt(pts_img, pts_campo)
    H_ref, erro = refinar_homografia(H, frame, modelo)
    return H, H_ref, erro


def main():
    p = argparse.ArgumentParser(description="Calibração do campo (homografia)")
    p.add_argument("video", type=Path)
    p.add_argument("--frame", type=int, default=0, help="frame usado na calibração (o vídeo será analisado a partir dele)")
    p.add_argument("--comprimento", type=float, default=105.0)
    p.add_argument("--largura", type=float, default=68.0)
    p.add_argument("--saida", type=Path, help="padrão: calibracoes/<nome do vídeo>.json")
    args = p.parse_args()

    frame = next(ler_frames(args.video, inicio=args.frame, maximo=1))
    modelo = ModeloCampo(args.comprimento, args.largura)
    radar = Radar(modelo, px_por_metro=3.0)
    escala = LARGURA_TELA / frame.shape[1]
    saida = args.saida or Path("calibracoes") / f"{args.video.stem}.json"

    pontos: dict[str, tuple[float, float]] = {}
    historico: list[str | None] = []  # ordem das ações, para o "voltar"
    estado = {"indice": 0}

    def ao_clicar(evento, x, y, *_):
        if evento == cv2.EVENT_LBUTTONDOWN and estado["indice"] < len(ORDEM) and y < frame.shape[0] * escala:
            nome = ORDEM[estado["indice"]]
            pontos[nome] = (x / escala, y / escala)  # volta para a resolução original
            historico.append(nome)
            estado["indice"] += 1

    janela = "Calibracao do campo"
    cv2.namedWindow(janela)
    cv2.setMouseCallback(janela, ao_clicar)

    while True:
        cv2.imshow(janela, montar_tela(frame, escala, modelo, radar, pontos, estado["indice"]))
        tecla = cv2.waitKey(30) & 0xFF
        if tecla == ord("q"):
            print("Saindo sem salvar.")
            break
        if tecla == ord("n") and estado["indice"] < len(ORDEM):
            historico.append(None)
            estado["indice"] += 1
        if tecla == ord("b") and historico:
            ultimo = historico.pop()
            if ultimo:
                pontos.pop(ultimo, None)
            estado["indice"] -= 1
        if tecla == ord("f"):
            if len(pontos) < 4:
                print("Marque pelo menos 4 pontos.")
                continue
            try:
                _, H, erro = calcular(frame, pontos, modelo)
            except np.linalg.LinAlgError:
                print("Não deu para calcular: os pontos estão todos na mesma linha? Marque pontos fora dela.")
                continue
            previa = frame.copy()
            desenhar_linhas_campo(previa, H, modelo, cor=(255, 0, 255), espessura=2)
            print(f"Erro médio das linhas após o refinamento: {erro:.2f} px  (bom: < 2 px)")
            cv2.imshow(janela, cv2.resize(previa, None, fx=escala, fy=escala))
            tecla2 = cv2.waitKey(0) & 0xFF
            if tecla2 == ord("s"):
                saida.parent.mkdir(parents=True, exist_ok=True)
                dados = {
                    "video": str(args.video),
                    "frame": args.frame,
                    "campo": {"comprimento": args.comprimento, "largura": args.largura},
                    "pontos": {k: [round(v[0], 1), round(v[1], 1)] for k, v in pontos.items()},
                }
                saida.write_text(json.dumps(dados, indent=2, ensure_ascii=False))
                print(f"Calibração salva em {saida}")
                break
            if tecla2 == ord("r"):
                pontos.clear(), historico.clear()
                estado["indice"] = 0
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
