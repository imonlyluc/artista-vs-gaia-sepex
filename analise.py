"""
Analise estatistica do experimento "Artista vs GAIA" (SEPEX 2026).

Entradas (pasta ./dados, ou a mesma pasta deste script):
  respostas_anonimizadas.csv  - uma linha por participante (P01..P44), data e resposta A/B de cada questao
  gabarito.csv                - em qual posicao (A/B) estava a obra do artista em cada questao

Como executar:
  uv run --no-project --with pandas --with scipy --with statsmodels python analise.py
  (ou: pip install pandas scipy statsmodels && python analise.py)

Saida: resultados impressos no terminal e gravados em resultados.txt

Observacao metodologica: cada participante responde 5 questoes, entao os 220 julgamentos NAO
sao independentes. Por isso a inferencia principal e feita no nivel do participante
(pontuacao 0-5) e com modelos que tratam o participante como cluster (GEE e bootstrap por
participante). Os testes binomiais por questao usam 44 respostas independentes cada
(uma por participante) e recebem correcao de Holm para comparacoes multiplas.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import cochrans_q
from statsmodels.stats.multitest import multipletests

PASTA = Path(__file__).resolve().parent
# Os CSVs ficam em ./dados no repositorio (ou na mesma pasta do script, se copiados juntos).
DADOS = PASTA / "dados" if (PASTA / "dados").is_dir() else PASTA
SEMENTE = 20261020
N_BOOT = 10_000

linhas_saida = []


def out(texto=""):
    print(texto)
    linhas_saida.append(texto)


def carregar():
    resp = pd.read_csv(DADOS / "respostas_anonimizadas.csv")
    gab = pd.read_csv(DADOS / "gabarito.csv")
    colunas = list(gab["coluna"])
    acerto = pd.DataFrame({"participante": resp["participante"], "data": resp["data"]})
    for _, g in gab.iterrows():
        acerto[g["personagem"]] = (resp[g["coluna"]] == g["resposta_artista"]).astype(int)
    escolheu_a = (resp[colunas] == "A").astype(int)
    escolheu_a.columns = list(gab["personagem"])
    return acerto, escolheu_a, list(gab["personagem"])


def formato_longo(largo, personagens, nome_valor):
    longo = largo.melt(id_vars=["participante"], value_vars=personagens,
                       var_name="personagem", value_name=nome_valor)
    return longo.sort_values(["participante", "personagem"]).reset_index(drop=True)


def gee_intercepto(longo, coluna_y):
    """Logistica GEE so com intercepto, correlacao intercambiavel por participante.
    H0: intercepto = 0  <=>  probabilidade = 50%."""
    y = longo[coluna_y].to_numpy()
    X = np.ones((len(y), 1))
    grupos = pd.factorize(longo["participante"])[0]
    modelo = sm.GEE(y, X, groups=grupos, family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable())
    res = modelo.fit()
    b, ep = res.params[0], res.bse[0]
    p = res.pvalues[0]
    ic = (b - 1.96 * ep, b + 1.96 * ep)
    inv = lambda v: 1 / (1 + np.exp(-v))
    rho = modelo.cov_struct.dep_params
    return inv(b), (inv(ic[0]), inv(ic[1])), p, rho


def main():
    acerto, escolheu_a, personagens = carregar()
    n = len(acerto)
    pont = acerto[personagens].sum(axis=1)
    rng = np.random.default_rng(SEMENTE)

    out("=" * 70)
    out("ARTISTA vs GAIA - ANALISE ESTATISTICA")
    out("=" * 70)
    out(f"Participantes: {n}   Julgamentos: {n * len(personagens)}")
    out(f"Acertos totais: {acerto[personagens].to_numpy().sum()} "
        f"({acerto[personagens].to_numpy().mean():.1%})")

    # 1) Nivel do participante -------------------------------------------------
    out("\n[1] ANALISE NO NIVEL DO PARTICIPANTE (unidade independente = pessoa)")
    out(f"Pontuacao media: {pont.mean():.2f} de 5 (DP {pont.std(ddof=1):.2f}; mediana {pont.median():.0f})")
    t = stats.ttest_1samp(pont, 2.5)
    ic_t = t.confidence_interval(0.95)
    out(f"Teste t (media = 2,5): t({n - 1}) = {t.statistic:.2f}, p = {t.pvalue:.4f}; "
        f"IC95% da media = [{ic_t.low:.2f}; {ic_t.high:.2f}]")
    w = stats.wilcoxon(pont - 2.5)
    out(f"Wilcoxon (mediana = 2,5): W = {w.statistic:.1f}, p = {w.pvalue:.4f}")
    d = (pont.mean() - 2.5) / pont.std(ddof=1)
    out(f"Tamanho de efeito (d de Cohen vs 2,5): {d:.2f}")
    maioria = int((pont >= 3).sum())
    b_maioria = stats.binomtest(maioria, n, 0.5)
    out(f"Acertaram a maioria (>=3): {maioria}/{n} ({maioria / n:.1%}); binomial p = {b_maioria.pvalue:.4f}")
    esperado = stats.binom.pmf(range(6), 5, 0.5) * n
    obs = np.bincount(pont, minlength=6)
    out("Distribuicao observada x esperada ao acaso (0..5 acertos):")
    out("  observada: " + ", ".join(str(int(v)) for v in obs))
    out("  esperada : " + ", ".join(f"{v:.1f}" for v in esperado))
    # agrupando caudas para que nenhuma celula esperada fique < 5
    obs_g = np.array([obs[0] + obs[1], obs[2], obs[3], obs[4] + obs[5]])
    esp_g = np.array([esperado[0] + esperado[1], esperado[2], esperado[3], esperado[4] + esperado[5]])
    qui = stats.chisquare(obs_g, esp_g)
    out(f"Qui-quadrado de aderencia (0-1 | 2 | 3 | 4-5): X2(3) = {qui.statistic:.2f}, p = {qui.pvalue:.4f}")

    # 2) Bootstrap por participante ---------------------------------------------
    out("\n[2] TAXA GLOBAL DE ACERTO COM BOOTSTRAP POR PARTICIPANTE")
    taxas = pont.to_numpy() / 5
    boot = np.array([rng.choice(taxas, size=n, replace=True).mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out(f"Taxa global: {taxas.mean():.1%}; IC95% bootstrap ({N_BOOT} reamostragens) = [{lo:.1%}; {hi:.1%}]")
    p_boot = (np.sum(boot - taxas.mean() + 0.5 >= taxas.mean()) + 1) / (N_BOOT + 1)
    out(f"p-valor bootstrap unilateral (H0: 50%): {p_boot:.4f}")

    # 3) GEE ---------------------------------------------------------------------
    out("\n[3] MODELO GEE (logistico, participante como cluster, correlacao intercambiavel)")
    longo = formato_longo(acerto, personagens, "acerto")
    prob, ic_p, p_gee, rho = gee_intercepto(longo, "acerto")
    out(f"Probabilidade de acerto estimada: {prob:.1%}; IC95% = [{ic_p[0]:.1%}; {ic_p[1]:.1%}]; p = {p_gee:.4f}")
    out(f"Correlacao intraparticipante estimada (rho): {float(np.ravel(rho)[0]):.3f}")

    # 4) Por personagem ------------------------------------------------------------
    out("\n[4] POR PERSONAGEM (44 respostas independentes cada) - binomial exato + Holm")
    pvals, linhas = [], []
    for p_ in personagens:
        k = int(acerto[p_].sum())
        bt = stats.binomtest(k, n, 0.5)
        ic = bt.proportion_ci(confidence_level=0.95, method="exact")
        pvals.append(bt.pvalue)
        linhas.append((p_, k, k / n, ic.low, ic.high, bt.pvalue))
    _, p_holm, _, _ = multipletests(pvals, alpha=0.05, method="holm")
    out(f"{'Personagem':<10}{'Acertos':>9}{'Taxa':>8}{'IC95% (Clopper-Pearson)':>27}{'p':>8}{'p Holm':>9}")
    for (p_, k, tx, l, h, pv), ph in zip(linhas, p_holm):
        out(f"{p_:<10}{k:>5}/{n:<3}{tx:>8.1%}      [{l:>6.1%}; {h:>6.1%}]{pv:>11.3f}{ph:>9.3f}")
    q = cochrans_q(acerto[personagens].to_numpy())
    out(f"Diferenca entre personagens (Q de Cochran): Q({len(personagens) - 1}) = {q.statistic:.2f}, p = {q.pvalue:.4f}")

    # 5) Vies de posicao ------------------------------------------------------------
    out("\n[5] VIES DE POSICAO (escolha da 'Imagem A')")
    longo_a = formato_longo(escolheu_a.assign(participante=acerto["participante"]), personagens, "escolheu_a")
    prob_a, ic_a, p_a, _ = gee_intercepto(longo_a, "escolheu_a")
    out(f"Proporcao de escolhas 'A': {escolheu_a.to_numpy().mean():.1%} "
        f"(GEE: {prob_a:.1%}; IC95% [{ic_a[0]:.1%}; {ic_a[1]:.1%}]; p = {p_a:.4f})")

    # 6) Por dia ------------------------------------------------------------------------
    out("\n[6] POR DIA DE COLETA (pontuacao media por participante; Kruskal-Wallis)")
    acerto["pontuacao"] = pont
    grupos = [g["pontuacao"].to_numpy() for _, g in acerto.groupby("data")]
    for dia, g in acerto.groupby("data"):
        out(f"  {dia}: n = {len(g):>2}, media = {g['pontuacao'].mean():.2f}, taxa = {g['pontuacao'].mean() / 5:.1%}")
    kw = stats.kruskal(*grupos)
    out(f"Kruskal-Wallis: H = {kw.statistic:.2f}, p = {kw.pvalue:.4f}")

    # 7) Sensibilidade: sem o par do Kratos -----------------------------------------
    # A imagem "GAIA" do Kratos e visualmente quase identica a imagem do artista
    # (mesmo render oficial), entao o par nao compara artista x IA de forma valida.
    out("\n[7] ANALISE DE SENSIBILIDADE - EXCLUINDO O PAR DO KRATOS")
    sem_kratos = [p_ for p_ in personagens if p_ != "Kratos"]
    pont4 = acerto[sem_kratos].sum(axis=1)
    out(f"Acertos: {int(pont4.sum())}/{n * 4} ({pont4.sum() / (n * 4):.1%})")
    t4 = stats.ttest_1samp(pont4, 2.0)
    ic4 = t4.confidence_interval(0.95)
    out(f"Pontuacao media: {pont4.mean():.2f} de 4; teste t (media = 2): t({n - 1}) = {t4.statistic:.2f}, "
        f"p = {t4.pvalue:.4f}; IC95% = [{ic4.low:.2f}; {ic4.high:.2f}]")
    longo4 = formato_longo(acerto, sem_kratos, "acerto")
    prob4, ic_p4, p_gee4, _ = gee_intercepto(longo4, "acerto")
    out(f"GEE: {prob4:.1%}; IC95% = [{ic_p4[0]:.1%}; {ic_p4[1]:.1%}]; p = {p_gee4:.4f}")

    (PASTA / "resultados.txt").write_text("\n".join(linhas_saida) + "\n", encoding="utf-8")
    out("\nResultados gravados em resultados.txt")


if __name__ == "__main__":
    main()
