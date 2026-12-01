# Plano do método: classificação multimodal OCT + OCTA com atenção (tarefa H3)

Documento de trabalho: define o que vai e o que não vai ser feito, e como. Arquitetura decidida a 30/11/2026
(secção 3.1), com base na literatura (secção 6) e nos resultados das baselines.

## 1. Problema
- Tarefa: classificar cada exame 6mm numa de 6 classes: NORMAL (91), AMD (43), DR (35), CSC (14), CNV (11),
  RVO (10); 204 exames.
- Entradas (decididas na ablação, `docs/02_PREPROCESSAMENTO.md`): 3 projeções OCTA a 384 px; 3 projeções OCT
  a 384 px + 7 B-scans distribuídos pelo volume. São três ramos de entrada (OCTA en-face, OCT en-face, OCT em profundidade).
- Hipótese: as patologias têm assinaturas vasculares e estruturais complementares; um mecanismo de atenção que
  combine as modalidades de forma adaptativa classifica melhor do que cada modalidade isolada e do que uma fusão
  simples. Exemplo: CNV: neovasos na retina externa (OCTA, OPL–BM) com alterações estruturais (OCT).

## 2. Ponto de partida
- Splits fixos: `results/splits/h3_multiclass_k5_seed42.json` (todos os modelos usam estes folds).
- Baselines do piloto (F1 macro, 1 seed, pré-processamento inicial): só OCTA 0,518 · só OCT 0,598 · fusão tardia 0,643.
- Baselines com o pré-processamento final (3 seeds × 5 folds; `results/h3_baselines/comparison_report.md`):

  | Modelo | F1 macro (folds) | F1 OOF [IC 95 %] | Δ fusão − modelo [IC 95 %] |
  |---|---|---|---|
  | Só OCTA | 0,490 ± 0,076 | 0,499 [0,433; 0,550] | +0,227 [+0,164; +0,286] |
  | Só OCT | 0,668 ± 0,116 | 0,684 [0,599; 0,752] | +0,042 [−0,020; +0,111] (p = 0,089) |
  | Fusão tardia | 0,730 ± 0,091 | 0,726 [0,650; 0,787] | - |
  | Só idade | 0,221 ± 0,071 | 0,240 [0,186; 0,293] | +0,486 |

  F1 por classe (OOF): só OCTA com RVO 0,75, CNV 0,13 e CSC 0,11; só OCT com CNV 0,57 e RVO 0,57; fusão com CNV 0,66,
  RVO 0,72, DR 0,74.

  Leitura: (1) a idade não explica o desempenho (0,24), mas a AMD é parcialmente previsível pela idade (F1 0,61 só
  com idade vs. 0,72 com imagem): a discutir; (2) o OCT é a modalidade dominante; o OCTA sozinho é fraco mas
  traz informação específica (RVO); (3) o ganho da fusão tardia sobre o melhor modelo unimodal (+0,04) não é
  estatisticamente conclusivo: é este o espaço que o método com atenção tem de demonstrar.

## 3. O que vai ser feito

### 3.1 Arquitetura: modelo hierárquico de atenção (decidido)
Implementação: `src/octa500/modelacao/models/attention.py`; configuração: `configs/models/hierarchical.yaml`.

Três ramos de entrada, cada um com uma ResNet-18 pré-treinada (ImageNet) e projeção 1×1 para d = 128:
OCTA en-face (mapa 12×12, 144 tokens), OCT en-face (144 tokens) e OCT em profundidade (7 B-scans, 7 tokens).

| Nível | Componente | O que faz | Problema dos dados a que responde |
|---|---|---|---|
| B | Atenção entre B-scans | *Pooling* por atenção com *gating* (MIL) sobre os 7 cortes, em vez da média | Os cortes distribuídos com média não ajudaram sozinhos (B3 = 0,595); a lesão aparece só em alguns cortes |
| C | Atenção cruzada bidirecional | Os tokens de cada modalidade consultam os das outras (1 bloco, 4 cabeças). As projeções OCT e OCTA estão registadas no mesmo referencial e recebem a mesma codificação posicional 2-D; os B-scans recebem posição 1-D do corte | Relacionar uma região vascular (OCTA) com a estrutura no mesmo local (OCT), p. ex. CNV |
| A | *Gating* por modalidade | Peso softmax de cada modalidade, por exame, antes do classificador | A contribuição do OCTA depende da classe (forte na RVO, fraca noutras); a concatenação deixa o OCT dominar |

Parâmetros: 34,2 M (encoders 33,5 M + fusão/atenção 0,6 M, +1,8 % face à fusão tardia). Os módulos novos usam
taxa de aprendizagem ×10 face aos encoders. Os pesos de atenção por exame (modalidade e B-scans) são guardados
nas previsões para a análise de interpretabilidade.

Excluído por decisão: encoders de *foundation models* (RETFound/OCTCube: ViT-L não permite *fine-tuning* numa GPU
de 4 GB e a evidência de ganho neste regime é fraca; possível ablação futura) e híbridos CNN-ViT (sem contributo de
fusão).

Ablação cumulativa (`configs/experiments/h3_attention.yaml`, `python run.py attention`): `hier_none` (toda a
atenção desligada), `hier_B`, `hier_BC`, `hier_BCA` (modelo completo) e `hier_A` (só *gating*), comparados com as
baselines `oct_only` e `late_fusion` reutilizadas, nos mesmos 5 folds × 3 seeds.

Critério de sucesso: o modelo completo supera o melhor unimodal (só OCT, 0,684) com IC 95 % da diferença acima de
zero, com melhorias no CNV e na RVO.

### 3.2 Protocolo de avaliação
- Mesmos 5 folds, 3 seeds por modelo.
- Métricas: F1 macro (principal), exatidão equilibrada, AUC por classe, matriz de confusão; destaque ao CNV.
- Comparação estatística: intervalos de confiança por *bootstrap* nas previsões *out-of-fold*; teste de McNemar
  (modelo proposto vs. fusão tardia).
- Referência de atalho: classificador só com a idade (fator de confundimento identificado no notebook 05).

### 3.3 Afinação
Grelha pequena (taxa de aprendizagem, *dropout*, ResNet-18 vs. 34) só na validação interna; os folds de teste
nunca são usados para escolher.

### 3.4 Ablações
1. Componentes de atenção (nenhuma = fusão tardia, A, B, A+B).
2. Remoção de uma modalidade no teste (dependência de cada modalidade).
3. Contributo de cada projeção OCTA (em especial OPL–BM para o CNV).

### 3.5 Interpretabilidade
Grad-CAM por modalidade, mapas de atenção cruzada, pesos médios de modalidade por classe; verificação de
plausibilidade clínica. Figuras em inglês.

### 3.6 Protótipo (`app/app.py`, especificação em `docs/PROTOTYPE_SPEC.md`)
v1: escolher exame por ID (carrega as imagens e alinha OS/OD automaticamente), classe verdadeira vs. prevista,
probabilidades, Grad-CAM e pesos de modalidade do modelo final.

## 4. O que não vai ser feito (âmbito)
- CNNs 3D sobre volumes completos (GPU de 4 GB, 204 exames): trabalho futuro.
- Transformers grandes treinados de raiz (ViT).
- Classe OTHERS e grupo 3mm (reintroduziria o atalho do grupo de aquisição).
- Segmentação, validação externa noutro dataset, uso clínico.
- Metadados (idade, sexo) como entrada do modelo (a idade só como referência de atalho).

## 5. Sequência
| Passo | O quê | Estado |
|---|---|---|
| 0 | Ablação do pré-processamento | concluída |
| 0b | Baselines H3 com o pré-processamento final (só OCTA, só OCT, fusão tardia, só idade) + comparação estatística | concluída |
| 1 | Decidir e implementar a arquitetura (B, C, A) | concluída |
| 2 | Ablação da atenção com 3 seeds (`python run.py attention`) | concluída: ver secção 7 |
| 2b | Afinação com Optuna (hier_BCA e hier_none) + avaliação final (`python run.py tune`) | concluída: ver secção 9 |
| 3 | Comparação estatística e ablações | por fazer |
| 4 | Interpretabilidade | por fazer |
| 5 | Modelo final no protótipo (v1) | por fazer |
| 6 | Escrita | no fim |


## 6. Literatura que fundamenta a decisão (pesquisa de 30/11/2026)
- Fusão OCT + OCTA com atenção cruzada: Badhon et al., *Cross-Modal Fusion of OCT and OCT angiography enface for
  Improved Diagnostics of Diabetic Retinopathy*, arXiv:2607.03959 (jul. 2026): atenção cruzada bidirecional entre
  B-scans OCT e OCTA en-face; a fusão supera o OCT sozinho em todos os cenários (só DR).
- Fusão cruzada em OCTA multicamada: Wei et al., *Leveraging Multimodal Fusion for Enhanced Diagnosis of Multiple
  Retinal Diseases in Ultra-wide OCTA* (CMF-Net), arXiv:2311.10331.
- Trabalho mais próximo no OCTA-500: Aydin, Tek & Turkan, *Retinal Disease Classification from Bimodal OCT and OCTA
  Using a CNN-ViT Hybrid Architecture* (MultiModalNet), UBMK 2025: ResNet101 (projeções OCTA) + ViT-L (B-scans),
  fusão por concatenação; 3 classes (AMD, DR, Normal), exatidão 94,59 %, protocolo não indicado. Não comparável
  diretamente com a H3 (6 classes, incluindo CNV, CSC e RVO).
- Lacuna (contribuição adaptativa das modalidades): Lin et al., *Frequency-Aligned Cross-Modal Learning with Top-K
  Wavelet Fusion and Dynamic Expert Routing for Enhanced Retinal Disease Diagnosis*, AAAI 2026: as fusões existentes
  (concatenação ou atenção) tratam as interações de forma indiscriminada, sem modulação adaptativa da contribuição de
  cada modalidade.
- Atenção entre B-scans: *B-Scan Attentive CNN for the Classification of Retinal OCT Volumes*, IEEE Signal
  Processing Letters (2020); Ilse et al., *Attention-based Deep Multiple Instance Learning*, ICML 2018.
- Foundation models: Zhou et al., RETFound, Nature 622 (2023); Du et al., *Detection of Disease Features on Retinal
  OCT Scans Using RETFound* (2024): desempenho comparável ao ResNet-50; OCTCube-M, arXiv:2408.11227: o benefício 3-D
  vem sobretudo do pré-treino.
- Dataset: Li et al., *OCTA-500*, Medical Image Analysis 93 (2024) 103092.


## 7. Resultados da ablação da atenção (hiperparâmetros por omissão): 30/11/2026
`results/h3_attention/comparison_report.md` (5 folds × 3 seeds; F1 macro OOF, IC 95 %):

| Modelo | F1 macro | CNV | RVO |
|---|---|---|---|
| Só OCT | 0,684 [0,599; 0,752] | 0,57 | 0,57 |
| Fusão tardia | 0,726 [0,650; 0,787] | 0,66 | 0,72 |
| hier_none (sem atenção) | 0,731 [0,662; 0,784] | 0,60 | 0,73 |
| hier_B | 0,717 [0,642; 0,777] | 0,62 | 0,67 |
| hier_BC | 0,660 [0,580; 0,725] | 0,39 | 0,63 |
| hier_BCA (completo) | 0,694 [0,622; 0,755] | 0,54 | 0,67 |
| hier_A | 0,675 [0,592; 0,739] | 0,59 | 0,58 |

- Com os hiperparâmetros definidos a priori, a atenção não melhorou a classificação (nenhuma diferença face ao
  modelo completo com IC 95 % a excluir zero).
- Sobreajuste: perda de treino final 0,06–0,09 em todos; melhor época de validação ~11–14 de 40.
- Interpretabilidade com sentido clínico: o *gating* dá mais peso ao OCTA na DR (0,33–0,41) e na RVO (0,31–0,44)
  e menos no NORMAL e no CNV (0,17–0,20); a atenção entre B-scans não é uniforme (peso máximo médio 0,35–0,37
  vs. 0,14 se uniforme).
- Nota: uma primeira execução reutilizou por erro os resultados da fusão tardia para o hier_BCA (erro de código,
  corrigido e coberto por teste); os valores acima são os da execução corrigida.

## 8. Protocolo de afinação com Optuna (fixado antes de correr)
Configuração: `configs/experiments/h3_tuning.yaml`; código: `src/octa500/modelacao/tuning.py`.
- Objetivo: F1 macro médio na validação interna dos 5 folds (os folds de teste nunca são usados na afinação).
- Comparação justa: o modelo completo (hier_BCA) e a mesma arquitetura sem atenção (hier_none) são afinados com
  o mesmo espaço e orçamento (25 tentativas cada); os parâmetros exclusivos da atenção só existem no hier_BCA.
- Espaço: lr dos encoders 3e-5–3e-4 (log); multiplicador dos módulos novos {1, 3, 10}; dimensão {64, 128};
  dropout da atenção 0,1–0,5 (só hier_BCA); dropout do classificador 0,2–0,6; *weight decay* 1e-5–1e-2 (log);
  *label smoothing* 0–0,2; inicialização {nenhuma, encoders da fusão tardia do mesmo fold e seed}; se inicializado,
  encoders congelados nas primeiras {0, 5} épocas.
- Procura: TPE (semente 42) com *pruning* pela mediana após cada fold (a partir de 5 tentativas completas);
  treino encurtado para 25 épocas com paciência 6 (melhores épocas observadas: 11–14).
- Avaliação final (uma única vez no teste): melhor configuração de cada estudo com as seeds 0, 1, 2; comparação
  com as baselines e com os modelos não afinados (IC 95 % por *bootstrap*; referência: hier_BCA afinado).
- Critério de sucesso: o mesmo da secção 3.1.


## 9. Resultados da afinação com Optuna: 01/12/2026
`results/h3_tuning/comparison_report.md`; melhores parâmetros em `results/h3_tuning/<estudo>/best_params.yaml`.

| Modelo | F1 validação (afinação) | F1 macro OOF teste [IC 95 %] | Exatidão equilibrada |
|---|---|---|---|
| Só OCT | - | 0,684 [0,599; 0,752] | 0,670 |
| Fusão tardia | - | 0,726 [0,650; 0,787] | 0,744 |
| hier_none (omissão) | - | 0,731 [0,662; 0,784] | 0,717 |
| hier_BCA (omissão) | - | 0,694 [0,622; 0,755] | 0,684 |
| hier_BCA afinado | 0,762 | 0,711 [0,638; 0,771] | 0,739 |
| hier_none afinado | 0,786 | 0,681 [0,607; 0,742] | 0,747 |

Diferenças face ao hier_BCA afinado (IC 95 %): só OCT +0,027 [−0,036; +0,098]; fusão tardia −0,015 [−0,063; +0,032];
hier_none afinado +0,030 [−0,016; +0,077] (p = 0,10). Nenhuma diferença entre modelos multimodais é
estatisticamente significativa; nenhum modelo supera o só OCT com IC a excluir zero (critério de sucesso não cumprido).

- Afinação: 25 tentativas por estudo (hier_BCA 21 completas + 4 interrompidas; hier_none 14 + 11). Melhor
  configuração do hier_BCA: lr 1,7e-4, multiplicador ×3, dimensão 64, dropout da atenção 0,19, dropout 0,40,
  *weight decay* 1,8e-4, *label smoothing* 0,14, sem inicialização em duas fases.
- Importância (fANOVA): regularização domina: *weight decay* (0,29 / 0,40), *label smoothing* (0,27 / 0,28) e lr;
  a inicialização em duas fases e a dimensão da atenção são irrelevantes.
- Otimismo da validação: F1 de validação 0,76–0,79 vs. 0,68–0,71 no teste: com ~25 exames por validação a
  seleção é ruidosa (o hier_none piorou após afinação: de 0,731 para 0,681).
- Interpretabilidade robusta: no modelo afinado o *gating* volta a dar mais peso ao OCTA na DR (0,39) e na RVO
  (0,40) do que no NORMAL, AMD, CNV e CSC (0,26–0,30), o mesmo padrão dos hiperparâmetros por omissão.

Conclusão provisória (H3): com 204 exames, todos os modelos multimodais ficam em 0,68–0,73 de F1 macro, sem diferenças
significativas; a atenção não traz ganho de desempenho mensurável, mas fornece pesos de modalidade clinicamente
coerentes (interpretabilidade) com desempenho equivalente à fusão simples.


## 10. Próximos passos (01/12/2026)
- A arquitetura hierárquica (secção 3.1) fica registada como primeira hipótese de arquitetura; o objetivo
  passa a ser construir um modelo melhor, incorporando ideias próprias, avaliado sempre com o mesmo protocolo
  (mesmos folds, várias seeds, ensemble, IC 95 %, regra de decisão fixada antes).
- Ensemble de seeds (análise exploratória posterior): melhora todos os modelos (+4 a +8 pontos); hier_none em
  ensemble supera o só OCT (+0,093, IC [+0,016; +0,172]): a confirmar com seeds novas.
- Tarefa H4 (só classes com dados suficientes): protocolo em `docs/04_TAREFA_H4.md`.
