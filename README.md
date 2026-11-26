# Medidor de estresse de samambaia - Lógica Fuzzy

Exercício Prático 4 - Inteligência Artificial (UFSJ) - Profa. Érica Carvalho

Integrantes do grupo: Igor Luís Galo e Yuri Codreanski Collinett Guimarães

## Descrição

Sistema de inferência fuzzy do tipo **Mamdani** que estima o nível de estresse de uma samambaia a partir de três entradas:

| Variável | Tipo | Universo | Termos fuzzy |
|---|---|---|---|
| Água disponível | Entrada | 0 a 6 (nível) | escassa, normal, excesso |
| Disponibilidade de luz | Entrada | 0 a 12000 lúmens/m² | insuficiente, ideal, alta, excessiva |
| Nutrientes no solo | Entrada | 0 a 10 (nível) | pobre, adequado, excessivo |
| Estresse | Saída | 0 a 10 | baixo, médio, alto |

- Funções de pertinência: trapezoidais (o termo "médio" da saída é triangular).
- Base de regras: 36 regras (3 x 4 x 3), uma para cada combinação de termos.
- Operador E = mínimo, agregação das regras = máximo, defuzzificação pelo **centroide**.

A explicação completa (problema, variáveis, regras, diagrama e defuzzificação) está no PDF `Exercicio_Pratico_4_Samambaia.pdf`.

## Arquivos

- `medidor_estresse_samambaia.py` - implementação completa do sistema fuzzy.
- `Exercicio_Pratico_4_Samambaia.pdf` - documento com as Partes 1 e 2.
- `README.md` - este arquivo.

## Requisitos

- Python 3.8 ou superior
- NumPy e Matplotlib (software livre)

Instalação das dependências:

```bash
pip install numpy matplotlib
```

Não é necessária nenhuma biblioteca de lógica fuzzy: as funções de pertinência, as regras e a inferência foram implementadas diretamente em NumPy.

## Como executar

### 1. Rodar os exemplos e gerar os gráficos

```bash
python medidor_estresse_samambaia.py
```

Isso imprime no terminal o resultado de 5 casos de teste (mostrando as pertinências, as regras ativadas e o estresse final) e salva três figuras na pasta atual:

- `fig_pertinencia.png` - funções de pertinência das entradas e da saída
- `fig_superficie.png` - superfícies de resposta do sistema
- `fig_defuzzificacao.png` - exemplo de agregação e centroide

### 2. Calcular o estresse para uma leitura específica

Passe, nesta ordem, **água**, **luz** (lúmens/m²) e **nutrientes**:

```bash
python medidor_estresse_samambaia.py 3 3000 5
```

Saída esperada:

```
=== Água = 3.0 | Luz = 3000.0 lm/m² | Nutrientes = 5.0 ===
Pertinência (água)      : {'normal': 1.0}
Pertinência (luz)       : {'ideal': 1.0}
Pertinência (nutrientes): {'adequado': 1.0}
Regras ativadas:
  SE água é normal E luz é ideal E nutrientes é adequado ENTÃO estresse é baixo  (força 1.00)
Estresse (centroide) = 1.55/10 -> samambaia tranquila
```

Interpretação do resultado: abaixo de 3,5 = samambaia tranquila; entre 3,5 e 6,5 = estresse moderado; acima de 6,5 = estresse severo.

### 3. Usar como módulo em outro código

```python
from medidor_estresse_samambaia import inferir

estresse = inferir(agua=1.5, luz=5500, nutr=3)
print(estresse)  # 5.0
```

## Ajustando o modelo

No início do arquivo `medidor_estresse_samambaia.py` ficam os dicionários `AGUA`, `LUZ`, `NUTR` e `ESTRESSE` (pontos dos trapézios) e os pesos `PESO_AGUA`, `PESO_LUZ` e `PESO_NUTR`, que geram a base de regras. Basta alterá-los para testar outros formatos de pertinência ou outras regras.
