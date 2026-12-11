# Artista vs GAIA — dados e análise (SEPEX 2026)

Dados anonimizados e procedimento de análise do experimento **Artista vs GAIA**, realizado na Semana de Ensino, Pesquisa e Extensão (SEPEX) do CEFET/RJ – UnED Nova Iguaçu, de 20 a 23 de outubro de 2026.

No estande, cinco pares de imagens (Batman, Kratos, Mario, Pikachu e Sonic) ficaram expostos. Em cada par, uma imagem era de autoria humana e a outra fora gerada com o assistente de engenharia de prompts GAIA. Os visitantes acessavam um Google Forms por QR Code e tentavam adivinhar, em cada par, qual imagem tinha sido feita por um artista.

## Conteúdo

| Arquivo | Descrição |
|---|---|
| `dados/respostas_anonimizadas.csv` | Uma linha por participante (P01–P44): data da resposta e alternativa escolhida (A ou B) em cada questão. Horários de envio foram removidos. |
| `dados/gabarito.csv` | Em qual posição (A ou B) estava a obra humana em cada questão. |
| `analise.py` | Script que reproduz todas as estatísticas do relatório. |
| `resultados.txt` | Saída completa do script. |

As imagens usadas no experimento não estão neste repositório porque incluem obras de terceiros protegidas por direitos autorais.

## Como reproduzir

Com [uv](https://docs.astral.sh/uv/):

```bash
uv run --no-project --with pandas --with scipy --with statsmodels python analise.py
```

Ou com pip:

```bash
pip install pandas scipy statsmodels
python analise.py
```

A semente do bootstrap é fixa (20261020), então os resultados são idênticos a cada execução.

## Análises realizadas

Cada participante responde às cinco questões, então os 220 julgamentos não são independentes. A inferência sobre a taxa global de acerto considera o participante como unidade:

1. Teste t e teste de Wilcoxon sobre a pontuação individual (0–5) contra o valor esperado ao acaso (2,5).
2. Intervalo de confiança por bootstrap, reamostrando participantes inteiros.
3. Regressão logística por GEE, com o participante como cluster e correlação intercambiável.
4. Por personagem: teste binomial exato com intervalo de Clopper-Pearson e correção de Holm; Q de Cochran para diferença entre personagens.
5. Viés de posição (escolha da "Imagem A") por GEE.
6. Comparação entre dias de coleta (Kruskal-Wallis).
7. Análise de sensibilidade sem o par do Kratos, cuja imagem "GAIA" é uma reconstrução 3D da mesma captura de tela usada como imagem humana.

## Principais resultados

- Taxa de acerto: 61,4% (135/220); IC95% por GEE de 52,6% a 69,4%; p = 0,011.
- Nenhum personagem difere do acaso após a correção de Holm; não há diferença entre personagens (Q de Cochran, p = 0,76).
- Sem o par do Kratos: 61,9% de acerto (p = 0,023).

## Autor

Lucas Vinícius da Silva Cordeiro — CEFET/RJ, UnED Nova Iguaçu.
