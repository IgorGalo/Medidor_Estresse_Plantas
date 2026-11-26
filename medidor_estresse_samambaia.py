"""
Exercício Prático 4 - Inteligência Artificial (UFSJ)
Medidor de estresse de samambaia - Sistema de inferência fuzzy (Mamdani)

Entradas : agua (nível de 0 a 6), luz (lúmens/m², de 0 a 12000) e
           nutrientes (nível de nutrientes no solo, de 0 a 10)
Saída    : estresse (de 0 a 10)

Implementação feita apenas com NumPy (e Matplotlib para os gráficos), sem
depender de bibliotecas de lógica fuzzy. As funções de pertinência trapezoidais
seguem a mesma definição de skfuzzy.trapmf.

Uso:
    python medidor_estresse_samambaia.py            # exemplos + gráficos
    python medidor_estresse_samambaia.py 1.5 7000 5  # água=1.5, luz=7000, nutrientes=5
"""
import sys
import numpy as np

# ----------------------------------------------------------------------------
# 1. Universos de discurso
# ----------------------------------------------------------------------------
U_AGUA = np.linspace(0, 6, 601)
U_LUZ = np.linspace(0, 12000, 1201)
U_NUTR = np.linspace(0, 10, 1001)
U_ESTRESSE = np.linspace(0, 10, 1001)


# ----------------------------------------------------------------------------
# 2. Funções de pertinência
# ----------------------------------------------------------------------------
def trapmf(x, a, b, c, d):
    """Trapézio: sobe de a até b, platô de b até c, desce de c até d."""
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    # lado esquerdo
    if b > a:
        y = np.where((x > a) & (x < b), (x - a) / (b - a), y)
    y = np.where((x >= b) & (x <= c), 1.0, y)
    # lado direito
    if d > c:
        y = np.where((x > c) & (x < d), (d - x) / (d - c), y)
    # trapézios "abertos" nas bordas (a == b ou c == d): o platô vale 1
    return y


def trimf(x, a, b, c):
    """Triângulo de vértices a, b, c."""
    return trapmf(x, a, b, b, c)


# Termos fuzzy (lidos a partir do esboço feito à mão)
AGUA = {
    "escassa": (0, 0, 1, 2),
    "normal": (1, 2, 3.5, 4),
    "excesso": (3, 4, 6, 6),
}

LUZ = {
    "insuficiente": (0, 0, 1000, 2000),
    "ideal": (0, 1000, 5000, 6000),
    "alta": (4000, 5000, 9000, 10000),
    "excessiva": (8000, 9000, 12000, 12000),
}

NUTR = {
    "pobre": (0, 0, 2, 4),
    "adequado": (2, 4, 6, 8),
    "excessivo": (6, 8, 10, 10),
}

ESTRESSE = {
    "baixo": (0, 0, 2, 4),
    "medio": (2, 5, 5, 8),  # triângulo (2, 5, 8)
    "alto": (6, 8, 10, 10),
}

# ----------------------------------------------------------------------------
# 3. Base de regras  (água, luz, nutrientes) -> estresse
#    AND = mínimo | implicação = corte (mínimo) | agregação = máximo
# ----------------------------------------------------------------------------
# Cada termo de entrada tem um "peso de problema" (0 = condição ideal). A soma
# dos pesos dá o termo de saída: 0 -> baixo | 1 ou 2 -> médio | 3 ou mais -> alto.
# Gera as 3 x 4 x 3 = 36 regras, uma para cada combinação de termos.
PESO_AGUA = {"escassa": 2, "normal": 0, "excesso": 2}
PESO_LUZ = {"insuficiente": 1, "ideal": 0, "alta": 1, "excessiva": 2}
PESO_NUTR = {"pobre": 1, "adequado": 0, "excessivo": 2}


def _saida(total):
    if total == 0:
        return "baixo"
    return "medio" if total <= 2 else "alto"


REGRAS = [
    (a, l, n, _saida(PESO_AGUA[a] + PESO_LUZ[l] + PESO_NUTR[n]))
    for n in NUTR
    for a in AGUA
    for l in LUZ
]


# ----------------------------------------------------------------------------
# 4. Inferência
# ----------------------------------------------------------------------------
def fuzzificar(valor, conjuntos):
    """Retorna o grau de pertinência do valor em cada termo da variável."""
    return {nome: float(trapmf(valor, *p)) for nome, p in conjuntos.items()}


def inferir(agua, luz, nutr, detalhar=False):
    """Calcula o nível de estresse (0-10) para uma leitura de água e luz."""
    agua = float(np.clip(agua, U_AGUA[0], U_AGUA[-1]))
    luz = float(np.clip(luz, U_LUZ[0], U_LUZ[-1]))
    nutr = float(np.clip(nutr, U_NUTR[0], U_NUTR[-1]))

    # 1) Fuzzificação
    mu_agua = fuzzificar(agua, AGUA)
    mu_luz = fuzzificar(luz, LUZ)
    mu_nutr = fuzzificar(nutr, NUTR)

    # 2) Avaliação das regras + 3) Agregação
    agregada = np.zeros_like(U_ESTRESSE)
    ativacoes = []
    for t_agua, t_luz, t_nutr, t_saida in REGRAS:
        forca = min(mu_agua[t_agua], mu_luz[t_luz], mu_nutr[t_nutr])  # AND = mínimo
        if forca > 0:
            ativacoes.append((t_agua, t_luz, t_nutr, t_saida, forca))
            corte = np.minimum(forca, trapmf(U_ESTRESSE, *ESTRESSE[t_saida]))
            agregada = np.maximum(agregada, corte)  # OR = máximo

    # 4) Defuzzificação pelo centroide
    if agregada.sum() == 0:
        resultado = float("nan")
    else:
        resultado = float((U_ESTRESSE * agregada).sum() / agregada.sum())

    if detalhar:
        return resultado, mu_agua, mu_luz, mu_nutr, ativacoes, agregada
    return resultado


def classificar(nivel):
    """Interpretação qualitativa do valor defuzzificado."""
    if nivel < 3.5:
        return "samambaia tranquila"
    if nivel < 6.5:
        return "samambaia com estresse moderado"
    return "samambaia em estresse severo"


def relatorio(agua, luz, nutr):
    r, mu_a, mu_l, mu_n, ativ, _ = inferir(agua, luz, nutr, detalhar=True)
    print(f"\n=== Água = {agua} | Luz = {luz} lm/m² | Nutrientes = {nutr} ===")
    print("Pertinência (água)      :", {k: round(v, 2) for k, v in mu_a.items() if v > 0})
    print("Pertinência (luz)       :", {k: round(v, 2) for k, v in mu_l.items() if v > 0})
    print("Pertinência (nutrientes):", {k: round(v, 2) for k, v in mu_n.items() if v > 0})
    print("Regras ativadas:")
    for ta, tl, tn, ts, f in ativ:
        print(f"  SE água é {ta} E luz é {tl} E nutrientes é {tn} ENTÃO estresse é {ts}  (força {f:.2f})")
    print(f"Estresse (centroide) = {r:.2f}/10 -> {classificar(r)}")
    return r


# ----------------------------------------------------------------------------
# 5. Gráficos
# ----------------------------------------------------------------------------
def gerar_graficos(pasta="."):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cores = ["#d62728", "#2ca02c", "#e6a800", "#8a2be2"]

    # Funções de pertinência
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for axi, (titulo, uni, conj, xl, cs) in zip(
        axs.ravel(),
        [
            ("Água disponível", U_AGUA, AGUA, "nível de água (0-6)", ["#d62728", "#2ca02c", "#8a2be2"]),
            ("Disponibilidade de luz", U_LUZ, LUZ, "lúmens/m²", cores),
            ("Nutrientes no solo", U_NUTR, NUTR, "nível de nutrientes (0-10)", ["#d62728", "#2ca02c", "#8a2be2"]),
            ("Estresse da samambaia (saída)", U_ESTRESSE, ESTRESSE, "estresse (0-10)", ["#2ca02c", "#e6a800", "#d62728"]),
        ],
    ):
        for (nome, p), c in zip(conj.items(), cs):
            axi.plot(uni, trapmf(uni, *p), lw=2.2, label=nome, color=c)
        axi.set_title(titulo)
        axi.set_xlabel(xl)
        axi.set_ylabel("pertinência")
        axi.set_ylim(-0.03, 1.05)
        axi.grid(alpha=0.3)
        axi.legend(loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{pasta}/fig_pertinencia.png", dpi=150)
    plt.close(fig)

    # Superfícies de resposta (fixando a terceira entrada)
    fig = plt.figure(figsize=(12, 5))
    A, L = np.meshgrid(np.linspace(0, 6, 31), np.linspace(0, 12000, 31))
    Z1 = np.vectorize(inferir)(A, L, 5.0)
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.plot_surface(A, L, Z1, cmap="RdYlGn_r", edgecolor="none")
    ax1.set_xlabel("Água"); ax1.set_ylabel("Luz (lm/m²)"); ax1.set_zlabel("Estresse")
    ax1.set_title("Água x Luz (nutrientes = 5)")
    ax1.view_init(elev=28, azim=-125)

    A2, N2 = np.meshgrid(np.linspace(0, 6, 31), np.linspace(0, 10, 31))
    Z2 = np.vectorize(inferir)(A2, 3000.0, N2)
    ax2 = fig.add_subplot(122, projection="3d")
    ax2.plot_surface(A2, N2, Z2, cmap="RdYlGn_r", edgecolor="none")
    ax2.set_xlabel("Água"); ax2.set_ylabel("Nutrientes"); ax2.set_zlabel("Estresse")
    ax2.set_title("Água x Nutrientes (luz = 3000 lm/m²)")
    ax2.view_init(elev=28, azim=-125)
    fig.tight_layout()
    fig.savefig(f"{pasta}/fig_superficie.png", dpi=150)
    plt.close(fig)

    # Exemplo de inferência (agregação + centroide)
    agua_ex, luz_ex, nutr_ex = 1.5, 5500, 3
    r, *_, agreg = inferir(agua_ex, luz_ex, nutr_ex, detalhar=True)
    fig, axx = plt.subplots(figsize=(7, 3.6))
    for (nome, p), c in zip(ESTRESSE.items(), ["#2ca02c", "#e6a800", "#d62728"]):
        axx.plot(U_ESTRESSE, trapmf(U_ESTRESSE, *p), "--", color=c, alpha=0.6, label=nome)
    axx.fill_between(U_ESTRESSE, agreg, color="#1f77b4", alpha=0.45, label="saída agregada")
    axx.axvline(r, color="k", lw=2, label=f"centroide = {r:.2f}")
    axx.set_title(f"Defuzzificação (água={agua_ex}, luz={luz_ex}, nutrientes={nutr_ex})")
    axx.set_xlabel("estresse (0-10)")
    axx.set_ylabel("pertinência")
    axx.legend(fontsize=8)
    axx.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{pasta}/fig_defuzzificacao.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
EXEMPLOS = [
    (3.0, 3000, 5),
    (0.5, 500, 1),
    (1.5, 5500, 3),
    (5.5, 11000, 9),
    (3.0, 3000, 9),
]

if __name__ == "__main__":
    if len(sys.argv) == 4:
        relatorio(float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
    else:
        for a, l, n in EXEMPLOS:
            relatorio(a, l, n)
        gerar_graficos(".")
        print("\nGráficos salvos: fig_pertinencia.png, fig_superficie.png, fig_defuzzificacao.png")
