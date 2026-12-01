# Especificação do protótipo

## Objetivo
Ferramenta de investigação que classifica patologias oculares a partir das imagens OCT e OCTA de um olho e mostra
que regiões das imagens contribuíram para a decisão. Uso apenas em investigação, não clínico.

## Utilizadores
- Investigadora: comparar modelos e analisar erros.
- Colaboradores de oftalmologia: rever previsões e explicações em demonstrações.

## Entradas
| Modalidade | Conteúdo |
|---|---|
| Projeções OCTA | FULL, ILM–OPL e OPL–BM como três canais |
| Projeções OCT | FULL, ILM–OPL e OPL–BM como três canais |
| B-scans OCT | cortes do volume OCT |

O pré-processamento é o mesmo do treino (`configs/base.yaml` e `results/preproc_ablation/chosen_preprocessing.yaml`).

## Saídas
- Classe prevista e probabilidade de cada classe.
- Mapa Grad-CAM por modalidade.
- Nos modelos com atenção, o peso de cada modalidade.

## Componentes
| Componente | Localização | Estado |
|---|---|---|
| Inferência e Grad-CAM | `src/octa500/modelacao/inference.py` | feito |
| Interface (versão 0.1) | `app/app.py` | feito, com modelos de entrada 2D |

## Versão 1 (a fazer)
- Escolher um exame do dataset pelo ID; as imagens são carregadas e pré-processadas automaticamente.
- Usar o modelo final da tarefa principal (H4a), incluindo os B-scans distribuídos pelo volume.
- Mostrar a classe verdadeira ao lado da prevista, as probabilidades, os pesos de cada modalidade e o Grad-CAM.

## Fora do âmbito
Segmentação, modelos 3D sobre o volume completo, validação externa e uso clínico.
