# Tarefa H4: classes com dados suficientes (protocolo fixado a 01/12/2026, antes de correr)

## 1. Motivação
Na H3 (6 classes, 204 exames), as classes raras (CNV com 11 exames, CSC com 14 e RVO com 10) tornam os resultados instáveis
(desvio do F1 entre folds 0,09–0,14) e nenhum modelo multimodal superou o só OCT com significado estatístico
(`docs/03_PLANO_METODO.md`, secções 7 e 9).

Análise exploratória (posterior aos resultados, a confirmar): com os modelos H3 existentes (ensemble de 3 seeds),
nos 169 exames NORMAL/AMD/DR:

| Modelo | F1 NORMAL/AMD/DR dentro do modelo de 6 classes | F1 restrito às 3 classes |
|---|---|---|
| Só OCT | 0,798 | 0,846 |
| Fusão tardia | 0,807 | 0,860 |
| hier_none | 0,856 | 0,904 |

As classes raras custam ~5 pontos às classes comuns (exames comuns classificados como raros e, sobretudo, exames
raros classificados como comuns). A vantagem multimodal mantém-se nas classes comuns (0,904 vs. 0,846).

A H3 não é abandonada: fica documentada como tarefa alargada; a H4 é avaliada como tarefa principal candidata,
com a justificação acima.

## 2. Variantes

| Variante | Classes | Exames (6mm) | Justificação |
|---|---|---|---|
| H4a (`configs/tasks/h4a_common.yaml`) | NORMAL 91 · AMD 43 · DR 35 | 169 | Só classes com dados suficientes; mesmas classes do MultiModalNet (OCTA-500, UBMK 2025) |
| H4b (`configs/tasks/h4b_amd_cnv.yaml`) | NORMAL 91 · AMD+CNV 54 · DR 35 | 180 | CNV é a forma neovascular da AMD: mantido dentro da AMD em vez de excluído |

CSC e RVO são excluídas em ambas.

## 3. Protocolo (fixado antes de correr)
- Pré-processamento final (escolhido na H3): `results/preproc_ablation/chosen_preprocessing.yaml`.
- Folds: 5, estratificados por classe, novos para cada tarefa (guardados em `results/splits/`).
- Modelos: só OCTA, só OCT, fusão tardia, hier_none e hier_BCA (primeira hipótese de arquitetura, hiperparâmetros
  por omissão) + referência só com idade.
- 5 seeds por modelo (0–4).
- Análise principal (ensemble de seeds): média das probabilidades das 5 seeds de cada modelo; F1 macro
  *out-of-fold* com IC 95 % por *bootstrap* (2000 reamostragens de exames); diferença emparelhada modelo − só OCT.
- Análise secundária: modelos individuais (métrica média das seeds), mesmo formato.
- Pergunta principal: algum modelo multimodal supera o só OCT com IC 95 % da diferença acima de zero?
- Efeito das classes raras (`scripts/analise_classes_raras.py`): nos mesmos 169 exames, com os mesmos modelos e
  seeds 0–2, F1 de NORMAL/AMD/DR nos modelos H3 (previsão de 6 classes e restrita) vs. modelos H4a.
- Comparação com a literatura: exatidão reportada (MultiModalNet: 94,59 % em AMD/DR/Normal, protocolo não indicado;
  comparação apenas indicativa).

## 4. Como correr
```powershell
python run.py h4                 # H4a, H4b e análise das classes raras (retomável)
python run.py h4 --report-only   # só refazer as comparações
```
Resultados: `results/h4a_common/comparison_report.md`, `results/h4b_amd_cnv/comparison_report.md`,
`results/h4_rare_class_effect/rare_class_effect.md`.

## 5. Resultados (01/12/2026)
Relatórios: `results/h4a_common/comparison_report.md`, `results/h4b_amd_cnv/comparison_report.md`,
`results/h4_rare_class_effect/rare_class_effect.md`. 5 modelos × 5 seeds, mesmos 5 folds; F1 macro OOF, IC 95 %.

### H4a: NORMAL / AMD / DR (169 exames)

| Modelo | Ensemble (análise principal): F1 [IC 95 %] | Δ vs. só OCT [IC 95 %] | Modelo individual: F1 | Δ vs. só OCT |
|---|---|---|---|---|
| Só OCTA | 0,774 [0,701; 0,839] | −0,066 | 0,741 | −0,097 |
| Só OCT | 0,840 [0,768; 0,896] | - | 0,838 | - |
| Fusão tardia | 0,894 [0,838; 0,940] | +0,054 [+0,004; +0,108] | 0,859 | +0,021 [−0,009; +0,053] |
| hier_none | 0,885 [0,828; 0,935] | +0,045 [−0,003; +0,097] | 0,860 | +0,022 [−0,013; +0,054] |
| hier_BCA | 0,912 [0,860; 0,955] | +0,072 [+0,021; +0,128] (p = 0,003) | 0,876 | +0,038 [+0,007; +0,068] |
| Só idade | 0,561 | −0,279 | 0,561 | −0,277 |

- Exatidão do hier_BCA: 92,3 % (ensemble), 89,1 % (individual). MultiModalNet: 94,59 % (protocolo não indicado;
  comparação apenas indicativa).
- F1 por classe do hier_BCA (ensemble): NORMAL 0,94 · AMD 0,93 · DR 0,87.
- hier_BCA vs. fusão tardia (ensemble): +0,018 [−0,025; +0,062]; vs. hier_none: +0,027 [−0,017; +0,074]. Nenhuma das diferenças é significativa.

### H4b: NORMAL / AMD+CNV / DR (180 exames)
Nenhum modelo multimodal supera o só OCT com significado estatístico (ensemble: fusão tardia +0,025 [−0,016; +0,068];
hier_BCA +0,021 [−0,022; +0,066]; só OCT 0,874). hier_BCA vs. fusão tardia: −0,004 [−0,031; +0,019].

### Efeito das classes raras (mesmos 169 exames, seeds 0–2, ensemble)
- Treinar sem as classes raras (H4a vs. previsão de 6 classes da H3) melhora pouco os modelos sem atenção
  (só OCT +0,014; fusão tardia +0,022; hier_none −0,004; todos não significativos) mas melhora muito o modelo com
  atenção: hier_BCA +0,072 [+0,022; +0,128] (de 0,857 para 0,929).
- Nota metodológica: a estimativa exploratória de ~5 pontos (secção 1) incluía também os exames raros previstos como
  comuns, que não existem na H4a; avaliado nos mesmos exames, o custo para os modelos sem atenção é de 1–2 pontos.

## 6. Leitura e decisão
- Na H4a, a pergunta principal tem resposta positiva: o modelo proposto (hier_BCA, primeira hipótese de
  arquitetura) supera o melhor unimodal com significado estatístico, tanto em ensemble (+0,072) como em modelo
  individual (+0,038). A fusão tardia em ensemble também o supera (+0,054).
- A atenção precisa de classes com dados suficientes: é o único modelo que beneficia claramente de retirar as
  classes raras; com classes de 10–14 exames (H3) ou com o CNV dentro da AMD (H4b), a atenção não ajuda.
- A vantagem da atenção sobre a fusão tardia (+0,018) ainda não é significativa: espaço para o modelo melhorado.
- Decisão: a H4a passa a tarefa principal; H3 e H4b ficam como análises alargadas. Ressalva: a H4a foi definida
  depois de ver os resultados da H3 (justificação na secção 1) e foram avaliadas duas variantes.
