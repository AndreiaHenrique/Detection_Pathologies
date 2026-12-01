# Decisão da tarefa experimental: estudo piloto (29/11/2026)

Decisão: tarefa H3: multiclasse completa no grupo 6mm, sem OTHERS (6 classes, 204 exames).

## 1. Hipóteses avaliadas

| | Tarefa | Grupos | Exames | Classes |
|---|---|---|---|---|
| H1 | NORMAL vs. patológico | 3mm + 6mm | 499 | NORMAL 250 · PATHOLOGICAL 249 |
| H2 | Multiclasse agrupada | 6mm | 204 | NORMAL 91 · AMD+CNV 54 · DR 35 · CSC+RVO 24 |
| H3 | Multiclasse completa (sem OTHERS) | 6mm | 204 | NORMAL 91 · AMD 43 · DR 35 · CSC 14 · CNV 11 · RVO 10 |

O exame 10388 (duplicado do 10333) foi excluído. OTHERS foi excluído em H2/H3 por ser heterogéneo.

## 2. Protocolo
- Três baselines por tarefa, nas mesmas condições: só OCTA (3 projeções), só OCT (3 B-scans centrais),
  fusão tardia (um encoder ResNet-18 pré-treinado por modalidade, concatenação de características).
- Validação cruzada estratificada a 5 folds por exame (por classe e grupo na H1), validação interna de 15 %
  para paragem antecipada; até 40 épocas; perda ponderada por classe.
- Configuração: `configs/pilot.yaml`. Resultados: `results/experiments/pilot/`.

## 3. Critérios de decisão (fixados antes de correr)

| Critério | Definição | Peso |
|---|---|---|
| Ganho multimodal | F1(fusão) − max(F1 OCTA, F1 OCT) | 0,35 |
| Margem para melhoria | 1 − melhor F1 | 0,20 |
| Estabilidade | − desvio-padrão médio do F1 entre folds | 0,20 |
| Casos na classe mais pequena | n.º de exames | 0,15 |
| Relevância clínica | nota 1–5 (H1 = 3, H2 = 4, H3 = 5) | 0,10 |

Cada critério é normalizado (min–max) entre as três tarefas antes da ponderação.

## 4. Resultados (F1 macro, média ± desvio entre folds)

| Tarefa | Só OCTA | Só OCT | Fusão tardia | Ganho multimodal |
|---|---|---|---|---|
| H1 | 0,819 ± 0,026 | 0,855 ± 0,021 | 0,864 ± 0,042 | +0,009 |
| H2 | 0,581 ± 0,180 | 0,683 ± 0,085 | 0,739 ± 0,127 | +0,056 |
| H3 | 0,518 ± 0,085 | 0,598 ± 0,040 | 0,643 ± 0,082 | +0,045 |

Matriz de decisão: H3 = 0,687 (1.º), H2 = 0,521, H1 = 0,350.

## 5. Análise complementar
- Sensibilidade aos pesos: a H3 ganha nas 20 perturbações testadas (cada peso ×0, ×0,5, ×1,5, ×2), com
  pesos iguais e sem o critério de casos por classe. Com normalização por ranking em vez de min–max ganha a H2
  (os ganhos multimodais de H2 e H3 são próximos; a H2 perde sobretudo por instabilidade entre folds:
  F1 da fusão de 0,55 a 0,91).
- H1: a fusão quase não acrescenta e a margem é pequena, pelo que não serve para demonstrar um método multimodal.
  Exatidão equilibrada da fusão por grupo: 3mm 0,80 · 6mm 0,84.
- H2: o grupo CSC+RVO é clinicamente heterogéneo: F1 0,56 agrupado vs. CSC 0,62 e RVO 0,71 separados na H3.
- H3: classe mais difícil é o CNV (F1 0,32; 3/11 corretos), confundido sobretudo com AMD: erro com sentido
  clínico (CNV é a forma neovascular da AMD) e alvo concreto para o mecanismo de atenção.
  F1 por classe (fusão): NORMAL 0,90 · AMD 0,76 · CNV 0,32 · DR 0,71 · CSC 0,62 · RVO 0,71.

## 6. Ressalvas
Baselines sem otimização e com uma única seed. A fusão supera a melhor modalidade isolada em 3 dos 5 folds
(H2 e H3): o ganho é consistente na média mas pequeno face à variância: as experiências seguintes usam 3 seeds
e comparação estatística.
