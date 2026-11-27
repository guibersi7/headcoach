"""
Assistente tático com LLM (Claude).

O LLM não "vê" o jogo: ele recebe as MÉTRICAS que nós calculamos (números
objetivos) e transforma isso num relatório de scout em linguagem de treinador.
Essa divisão é importante:
  - os números vêm do nosso código (verificáveis, reproduzíveis);
  - a interpretação e a escrita vêm do modelo;
  - a decisão final é do treinador.
"""

import json

import anthropic

MODELO = "claude-opus-5-5"

INSTRUCOES = """Você é um analista de desempenho de futebol que trabalha para a comissão técnica.
Você recebe métricas objetivas de um adversário, calculadas a partir de dados de tracking e eventos.

Escreva um relatório de scout em português, direto e prático, com estas seções:
1. Resumo do adversário (3 a 5 frases)
2. Como eles se organizam sem a bola (bloco, altura da linha, compactação)
3. Como eles se organizam com a bola
4. Pontos fracos explorados pelos dados (cite os números que sustentam cada ponto)
5. Plano de jogo sugerido: sistema tático, comportamento com e sem bola, e 3 gatilhos para os jogadores
6. O que os dados NÃO mostram e precisa ser confirmado assistindo ao vídeo

Regras: baseie cada afirmação nas métricas fornecidas. Se uma conclusão for uma inferência, diga que é.
Não invente números."""


def montar_prompt(metricas: dict, contexto: str = "") -> str:
    """Junta as métricas (em JSON) com um contexto opcional do treinador."""
    texto = "Métricas do adversário:\n```json\n" + json.dumps(metricas, ensure_ascii=False, indent=2) + "\n```"
    if contexto:
        texto += f"\n\nContexto do nosso time (dado pelo treinador):\n{contexto}"
    return texto


def gerar_relatorio(metricas: dict, contexto: str = "") -> str:
    """
    Chama o Claude e devolve o relatório em texto (markdown).

    Precisa de credenciais: variável de ambiente ANTHROPIC_API_KEY
    (crie uma chave em https://platform.claude.com) ou login via `ant auth login`.
    """
    client = anthropic.Anthropic()
    resposta = client.beta.messages.create(
        model=MODELO,
        max_tokens=16000,
        system=INSTRUCOES,
        output_config={"effort": "high"},
        # Se o modelo principal recusar por algum filtro de segurança,
        # a API tenta automaticamente um modelo alternativo.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": montar_prompt(metricas, contexto)}],
    )
    if resposta.stop_reason == "refusal":
        raise RuntimeError("O modelo recusou a solicitação.")
    return "".join(b.text for b in resposta.content if b.type == "text")
