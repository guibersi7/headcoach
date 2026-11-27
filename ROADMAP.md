# HeadCoach — Análise tática de futebol com ML/AI

Objetivo: a partir de vídeos de um time jogando, extrair dados, encontrar padrões
e falhas no sistema tático e apoiar decisões do treinador (como enfrentar o
adversário e como montar o próprio sistema).

## A ideia central: três camadas

```
 VÍDEO ──► [1. Percepção] ──► DADOS ──► [2. Análise] ──► PADRÕES ──► [3. Decisão] ──► RELATÓRIO
           visão computacional         métricas táticas              recomendações
           (quem está onde, a          (bloco, linhas, espaços,      (onde atacar, como
            cada frame)                 pressão, transições)          pressionar, qual sistema)
```

- **Percepção** é a parte mais difícil tecnicamente (transformar vídeo em coordenadas x,y de cada jogador e da bola).
- **Análise** é onde está o valor para o treinador.
- **Decisão**: a IA não "escolhe o melhor sistema" sozinha. Ela mostra evidências
  ("o lateral esquerdo deles sobe e deixa 25 m de espaço nas costas em 70% das
  transições"), e o treinador decide. Um LLM (Claude) pode transformar as métricas num relatório de scout.

**Estratégia:** construir a camada 2 primeiro com **dados públicos já prontos**
(eventos e tracking profissionais). Depois construir a camada 1 para gerar
dados no **mesmo formato** a partir de vídeo próprio. Assim o projeto entrega
resultado desde o início e as partes se encaixam no fim.

---

## Fase 0 — Fundamentos (2–4 semanas, em paralelo com o resto)

- Python + pandas + numpy + matplotlib (Jupyter notebooks).
- Futebol analítico:
  - YouTube: **Friends of Tracking** (curso gratuito, com código: pitch control, xT, tracking).
  - Livro: *Soccermatics* (David Sumpter).
  - Tática: *A Pirâmide Invertida* (Jonathan Wilson); conteúdos de jogo posicional / Juego de Posición.
- Conceitos a dominar: xG, xT, PPDA, pass network, pitch control, bloco alto/médio/baixo,
  compactação, distância entre linhas, gatilhos de pressão, transições.

## Fase 1 — Dados de evento (StatsBomb Open Data)

Dados gratuitos de jogos reais (passes, finalizações, pressões, com coordenadas).

- Bibliotecas: `statsbombpy`, `mplsoccer`, `kloppy`.
- Entregas:
  - Mapa de calor e posição média por jogador → **detectar a formação real** (não a "oficial").
  - **Rede de passes** (quem conecta com quem, por onde o time constrói).
  - Onde o time **perde a bola** e onde **recupera**.
  - PPDA (intensidade da pressão) por período do jogo.
  - **xT (Expected Threat)**: quais zonas/jogadas geram perigo.

## Fase 2 — Dados de tracking (Metrica Sports sample / SkillCorner open data)

Posição de todos os 22 jogadores + bola, 25 vezes por segundo.

- Entregas:
  - Altura da linha defensiva, largura e profundidade do bloco ao longo do jogo.
  - Distância entre linhas (defesa–meio–ataque) → **onde abre espaço**.
  - **Pitch control** (quem domina cada zona do campo em cada momento).
  - Comportamento em transição: quanto tempo o time leva para se reorganizar.
  - Clustering de "fases do jogo" (construção, bloco defensivo, contra-ataque).

## Fase 3 — Visão computacional (vídeo → tracking)

Gerar o mesmo formato de dados da Fase 2 a partir de vídeo.

1. **Detecção**: YOLO (`ultralytics`) para jogadores, goleiros, árbitros e bola.
2. **Tracking**: ByteTrack (`supervision`) para manter o ID de cada jogador entre frames.
3. **Separação por time**: cor da camisa (KMeans) ou embeddings (SigLIP + UMAP + KMeans).
4. **Homografia**: detectar pontos-chave do campo e projetar pixels → coordenadas reais (metros).
5. Exportar no formato da Fase 2 → reaproveita toda a análise.

- Referência excelente: repositório **roboflow/sports** (faz exatamente esse pipeline).
- Tipo de vídeo importa muito: câmera tática / panorâmica (Veo, Hudl, Trace — comuns em
  times universitários nos EUA) é muito melhor que transmissão de TV, que corta, dá zoom e mostra replay.

## Fase 4 — Padrões e falhas automáticas

- Relatório de adversário gerado a partir de 1+ jogos:
  - Formação com e sem bola; como constrói (saída de 3? lateral por dentro?).
  - Zonas vulneráveis (espaço entre linhas, costas dos laterais, lado fraco).
  - Gatilhos de pressão deles e como quebrá-los.
  - Jogadores-chave (mais envolvidos, mais perigosos).
- Comparação "nosso sistema × sistema deles" com base nas métricas.

## Fase 5 — Assistente tático com LLM

- Claude recebe as métricas estruturadas + clipes marcados e escreve o relatório de scout,
  sugere plano de jogo e responde perguntas ("como eles saem jogando sob pressão alta?").
- Interface simples (Streamlit ou web) para o staff usar.

---

## Stack

| Área | Ferramentas |
|---|---|
| Linguagem | Python 3.11+ (gerenciado com `uv`) |
| Dados | pandas, numpy, kloppy, statsbombpy |
| Visualização | mplsoccer, matplotlib, plotly |
| Visão computacional | ultralytics (YOLO), supervision, opencv |
| ML | scikit-learn, (depois) PyTorch |
| App | Streamlit |
| LLM | Claude API |

Hardware: o Mac M2 Pro roda inferência de YOLO via `mps`. Para treinar modelos,
usar Google Colab / Kaggle (GPU grátis).

## Status

| Fase | Status | Próximo passo |
|---|---|---|
| 0 Fundamentos | contínuo | Friends of Tracking + Soccermatics |
| 1 Eventos | ✅ notebook pronto | exercícios do notebook; outros jogos |
| 2 Tracking | ✅ notebook pronto | pitch control (Voronoi) |
| 3 Visão computacional | ✅ pipeline v1 (detecção, times, rastreamento, desenho) + ✅ homografia (metros, câmera em movimento, radar, CSV) | detecção automática dos pontos do campo; rastreador em metros; fine-tuning da bola |
| 4 Padrões e falhas | ✅ v1 (formação, espaços, compactação, transição) | gatilhos de pressão; rodar com dados da Fase 3 |
| 5 Assistente IA | ✅ v1 (relatório a partir do JSON) | chat com tool use; interface Streamlit |

## Bônus para a carreira

- Esse projeto é portfólio forte para a aplicação de Ciência da Computação **e** para chegar no
  staff do time da faculdade: chegar com um relatório de adversário pronto vale mais que um currículo.
- Publicar análises (GitHub + LinkedIn/X) cria visibilidade na comunidade de football analytics.
