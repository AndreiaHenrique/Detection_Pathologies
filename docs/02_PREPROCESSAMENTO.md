# Pré-processamento: opções, ablação e decisão (tarefa H3)

Estado: ablação concluída (30/11/2026). Decisão final na secção 6 e em
`results/preproc_ablation/chosen_preprocessing.yaml`.

## 1. Factos dos dados que motivam as opções (grupo 6mm; notebooks 03–05)

| Facto | Fonte | Implicação |
|---|---|---|
| Projeções 400×400 px para 6 mm (~15 µm/px) | `03_resumo_dimensoes_imagens.csv` | Reduzir para 224 px perde ~metade da resolução (capilares com 1–2 px) |
| B-scans OCT 400 (largura) × 640 (profundidade); 400 cortes por volume | idem | Redimensionar para 224×224 achata a profundidade 1,6×; grande parte das 640 linhas é fundo |
| OCTA ILM–OPL e OPL–BM com 52 e 44 níveis de cinzento | `03_resumo_radiometrico.csv` | Imagens quantizadas: aumentar contraste (ex.: CLAHE) não cria informação |
| Correlação OCTA–OCTA entre camadas 0,69; OCT–OCTA 0,10–0,28 | `05_correlacao_entre_projecoes_resumo.csv` | Camadas OCTA parcialmente redundantes; OCT e OCTA complementares (suporta a abordagem multimodal) |
| OS e OD coincidem com inversão cima–baixo (r = 0,98 OCT; 0,93 OCTA) | `05_lateralidade_imagens_medias.csv` | Alinhamento de OS com OD justificado |
| B-scans OCTA: 79 % zeros, máximo 97 | `03_resumo_radiometrico.csv` | Pouco informativos; as projeções já os resumem |

Incoerência detetada na configuração do piloto: alinhar OS com OD e aplicar inversão cima–baixo aleatória
anula parcialmente o alinhamento; foi testado na etapa 5.

## 2. Opções implementadas (`configs/base.yaml`, `src/octa500/modelacao/dataset.py`)

| Opção | Implementação |
|---|---|
| Recorte da retina (B-scans) | Janela fixa de 400 linhas centrada no centróide de intensidade das linhas mais brilhantes (banda retiniana), seguida de redimensionamento para 224×224 |
| B1: B-scans centrais | 3 cortes (centro −5, 0, +5) como canais |
| B2: projeções OCT | OCT(FULL), OCT(ILM_OPL), OCT(OPL_BM) como canais |
| B3: B-scans distribuídos | 7 cortes entre 10 % e 90 % do volume; cada um com os vizinhos ±2 como canais (contexto 3-D local); encoder partilhado e média das características dos 7 cortes |
| B4 | B2 + B3 (três ramos) |
| Resolução | 224 ou 384 px nas projeções (B-scans mantêm 224) |
| Normalização | ImageNet, ou z-score por representação (média/desvio por canal calculados só nos exames de treino de cada fold) |
| Lateralidade | alinhar OS com OD (inversão cima–baixo das projeções OS) e/ou inversão aleatória como aumento de dados |
| Aumento de dados comum | rotação ±10°, translação ±5 %, escala 0,95–1,05 |

Excluído por decisão: B-scans OCTA, CLAHE, remoção de speckle, aplanamento pela RPE, sobreamostragem
(o desequilíbrio é tratado na função de perda).

## 3. Verificação
- Figura: `results/figures/06_preprocessing_examples.png/.pdf`, com um exame por classe: projeção OCTA antes e
  depois do alinhamento, B-scan central com a janela de recorte, B-scan recortado e os 7 cortes da opção B3.
- Recorte: `results/tables/06_retina_crop_check.csv`. Nos 204 exames a janela começa entre a linha 82 e 197
  (mediana 139) e nenhuma toca nas margens da imagem (retina sempre contida).

## 4. Desenho da ablação (`configs/preproc_ablation.yaml`)
- Modelo de referência: fusão tardia (ResNet-18 × 2), tarefa H3, mesmos 5 folds, 3 seeds por opção.
- Desenho sequencial, um fator por etapa; a opção vencedora passa às etapas seguintes.
- Regra de decisão (fixada antes): a primeira opção de cada etapa (a mais simples ou a atual) só é substituída
  se outra tiver F1 macro médio superior em ≥ 0,01.

| Etapa | Pergunta | Opções (a primeira é a de referência) |
|---|---|---|
| 1 | Recortar os B-scans à volta da retina? | profundidade inteira · recorte |
| 2 | Que representação do OCT? | B1 · B2 · B3 · B4 |
| 3 | Resolução das projeções? | 224 · 384 |
| 4 | Normalização? | ImageNet · z-score por representação |
| 5 | Lateralidade? | alinhar sem inversão · inverter sem alinhar · alinhar e inverter (piloto) |

## 5. Como correr
```powershell
python run.py figure                  # figura + verificação do recorte
python run.py ablation                # ablação (retoma se interrompida)
python run.py ablation --report-only  # só refazer o relatório
```
(também em *Run and Debug* no VS Code).

Saídas em `results/preproc_ablation/`: `preproc_ablation_report.md` (tabelas por etapa, F1 por classe, decisões),
`preproc_ablation_options.csv`, `chosen_preprocessing.yaml`, `runs/` (resultados de cada configuração).

## 6. Resultados e decisão

F1 macro, média ± desvio sobre 15 execuções (5 folds × 3 seeds). Relatório completo, com F1 por classe:
`results/preproc_ablation/preproc_ablation_report.md`.

| Etapa | Opções (F1 macro) | Escolhida | Ganho |
|---|---|---|---|
| 1. Recorte dos B-scans | profundidade inteira 0,602 · recorte 0,604 | profundidade inteira | +0,002 (< 0,01) |
| 2. Representação do OCT | B1 0,602 · B2 0,619 · B3 0,595 · B4 0,681 | B4 (projeções OCT + 7 B-scans) | +0,079 |
| 3. Resolução das projeções | 224 0,681 · 384 0,727 | 384 | +0,046 |
| 4. Normalização | ImageNet 0,727 · z-score 0,709 | ImageNet | −0,018 (z-score pior) |
| 5. Lateralidade | alinhar sem inversão 0,671 · inverter sem alinhar 0,730 · alinhar e inverter 0,727 | inverter sem alinhar | +0,059 face à opção de referência |

Pré-processamento final (H3): OCTA (3 projeções) + OCT (3 projeções) a 384×384 + 7 B-scans distribuídos pelo
volume (profundidade inteira, 224×224, vizinhos ±2 como canais); normalização ImageNet; sem alinhamento de OS com OD;
inversão cima–baixo aleatória e transformações afins leves como aumento de dados. Lotes de 8 com acumulação de
gradiente ×2 (lote efetivo 16).

Efeito global (fusão tardia, mesmas condições): F1 macro de 0,602 para 0,730 (+0,128); exatidão equilibrada
de 0,604 para 0,744. A classe mais beneficiada é o CNV: F1 de 0,27 para 0,66.

### Leitura
- Representação do OCT: projeções OCT (B2) ou B-scans distribuídos (B3) sozinhos quase não ajudam; juntos (B4)
  ganham +0,08: informação en-face e em profundidade complementares, mesmo dentro da modalidade OCT.
- Resolução: 384 px melhora sobretudo CNV (de 0,60 para 0,71) e RVO (de 0,60 para 0,69), coerente com a perda de detalhe
  capilar a 224 px.
- Lateralidade: o que importa é a inversão cima–baixo como aumento de dados (duplica a variabilidade com
  imagens anatomicamente plausíveis); com ela, alinhar ou não é indiferente (0,727 vs. 0,730). Sem ela o CNV cai para 0,24.
- Recorte e z-score não trouxeram ganho; mantidas as opções mais simples.

### Limitações
- Desenho sequencial: as interações não foram todas testadas (ex.: o recorte foi decidido com B1 e não voltou a ser
  testado com B4).
- As opções foram escolhidas com os mesmos folds usados para avaliar, pelo que a estimativa é ligeiramente otimista. Mitigação:
  poucas opções, regra fixada antes e diferenças grandes face à variação entre seeds nas etapas 2, 3 e 5; os
  modelos seguintes são comparados todos com este mesmo pré-processamento.
- Variação entre folds elevada (desvio 0,07–0,13): as diferenças < 0,02 (etapas 1 e 4; alinhamento na etapa 5)
  não são conclusivas.
