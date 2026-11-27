# HeadCoach ⚽🤖

Análise tática de futebol com **visão computacional, machine learning e IA**.

A ideia: rodar vídeos de um time jogando, transformar em dados, encontrar **padrões e falhas no sistema tático** e apoiar a comissão técnica a montar o plano de jogo.

```
 VÍDEO ──► [Percepção] ──► DADOS ──► [Análise] ──► PADRÕES ──► [Decisão] ──► RELATÓRIO
           visão computacional       métricas táticas          IA + treinador
```

O código é escrito para **aprender**: cada arquivo tem comentários explicando o que cada parte faz e por quê.

## Fases

| Fase | Notebook | O que faz | Dados |
|---|---|---|---|
| 1 | [`01_fase1_eventos`](notebooks/01_fase1_eventos.ipynb) | Rede de passes, formação real, perdas/recuperações, PPDA | StatsBomb Open Data (final da Copa 2022) |
| 2 | [`02_fase2_tracking`](notebooks/02_fase2_tracking.ipynb) | Bloco (altura, largura, profundidade), espaço entre linhas, velocidade | Metrica Sports (tracking 25 fps) |
| 3 | [`03_fase3_visao_computacional`](notebooks/03_fase3_visao_computacional.ipynb) | Detecção de jogadores no vídeo, times por cor, rastreamento, desenho tático | Vídeo de jogo |
| 3b | [`03b_fase3_homografia`](notebooks/03b_fase3_homografia.ipynb) | Homografia: pixels → metros, acompanhamento da câmera, radar, velocidade em km/h | Vídeo de jogo + calibração |
| 4 | [`04_fase4_padroes_e_falhas`](notebooks/04_fase4_padroes_e_falhas.ipynb) | Sistema com/sem bola, mapa de espaços livres, compactação, transição defensiva | Metrica Sports |
| 5 | [`05_fase5_assistente_ia`](notebooks/05_fase5_assistente_ia.ipynb) | Relatório de scout e plano de jogo gerados pelo Claude a partir das métricas | Saída da Fase 4 |

Plano completo e próximos passos: [ROADMAP.md](ROADMAP.md).

## Detecção no vídeo

`scripts/analisar_video.py` gera um vídeo anotado com:

- **caixa + ID** em cada jogador (adversário em vermelho, nosso time em azul, árbitros em cinza)
- **rastro de movimento** de cada jogador
- **linhas conectando** cada adversário aos companheiros mais próximos (estrutura do time)
- **bloco do adversário**: área ocupada pelo time, mostrando compactação e espaços

```bash
uv run python scripts/analisar_video.py data/videos/meu_jogo.mp4 --adversario 1
uv run python scripts/analisar_video.py data/videos/meu_jogo.mp4 --ambos --max-frames 250
```

### Com homografia (posições em metros)

Calibre o campo uma vez por vídeo, clicando em pontos conhecidos (meio-campo, círculo central, cantos da área):

```bash
uv run python scripts/calibrar_campo.py data/videos/meu_jogo.mp4
uv run python scripts/analisar_video.py data/videos/meu_jogo.mp4 --calibracao calibracoes/meu_jogo.json --linhas-campo
```

Isso adiciona ao vídeo a **velocidade de cada jogador (km/h)**, o **tamanho do bloco adversário em metros** e um **radar** (minimapa visto de cima), e salva `data/output/meu_jogo_tracking.csv` com a posição de cada jogador em metros, frame a frame.
A homografia é refinada automaticamente pelas linhas brancas do gramado e acompanha o movimento da câmera (giro e zoom).

O pipeline (em `src/headcoach/vision/`) foi escrito à mão, etapa por etapa:

| Arquivo | O que faz |
|---|---|
| `video.py` | Lê e grava vídeo frame a frame (OpenCV) |
| `campo.py` | Encontra o gramado por cor (HSV) para descartar quem está fora de campo |
| `detector.py` | Detecta pessoas e bola com YOLO pré-treinado |
| `rastreador.py` | Rastreador do zero: previsão por velocidade + Algoritmo Húngaro |
| `times.py` | Separa os times pela cor da camisa com K-Means (aprendizado não supervisionado) |
| `desenho.py` | Caixas, elipses, rastros, conexões e bloco |
| `modelo_campo.py` | Geometria oficial do campo (linhas, áreas, círculo) em metros |
| `homografia.py` | Homografia do zero (DLT + SVD), refinamento pelas linhas do campo, acompanhamento da câmera (ORB + RANSAC) |
| `radar.py` | Minimapa visto de cima |
| `pipeline.py` | Junta tudo |

## Como rodar

Pré-requisitos: [uv](https://docs.astral.sh/uv/) e `ffmpeg`.

```bash
git clone https://github.com/guibersi7/headcoach.git
cd headcoach
uv sync                          # cria o ambiente e instala tudo (Python 3.11)
uv run jupyter lab               # abre os notebooks
```

Os dados são baixados automaticamente na primeira execução de cada notebook (ver [data/README.md](data/README.md)).
Para a Fase 5, defina `ANTHROPIC_API_KEY`.

## Estrutura

```
headcoach/
  notebooks/            # um notebook por fase, com explicações
  scripts/              # ferramentas de linha de comando (análise de vídeo, calibração do campo)
  calibracoes/          # calibrações de campo (JSON com os pontos clicados)
  src/headcoach/
    events/             # Fase 1: dados de evento (StatsBomb)
    tracking/           # Fase 2: dados de tracking (Metrica)
    vision/             # Fase 3: visão computacional
    tactics/            # Fase 4: métricas e padrões táticos
    assistant/          # Fase 5: relatório com IA
  data/                 # dados locais (fora do git)
```

## Créditos dos dados

- [StatsBomb Open Data](https://github.com/statsbomb/open-data)
- [Metrica Sports sample data](https://github.com/metrica-sports/sample-data)
- Vídeo de exemplo: o mesmo usado em [roboflow/sports](https://github.com/roboflow/sports) (DFL Bundesliga)
- Inspiração: série [Friends of Tracking](https://www.youtube.com/@friendsoftracking755)
