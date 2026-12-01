# Dissertação OCTA-500

Aprendizagem Profunda Baseada em Atenção Multimodal para a Deteção de Patologias em Imagens Oculares.
Mestrado em Engenharia e Ciência de Dados, UTAD.

Este repositório contém o código, as configurações e os resultados da dissertação: a análise exploratória do
dataset OCTA-500 (OCT e OCTA), a seleção da tarefa, o pré-processamento, os modelos de referência, o modelo
multimodal com atenção e o protótipo.

## Estado do trabalho

| Fase | Estado | Documentação |
|---|---|---|
| Análise exploratória e organização do dataset | concluída | `notebooks/`, `docs/relatorios/` |
| Seleção da tarefa (estudo piloto H1, H2, H3) | concluída | `docs/01_DECISAO_TAREFA.md` |
| Pré-processamento (ablação) | concluída | `docs/02_PREPROCESSAMENTO.md` |
| Modelos de referência, arquitetura com atenção e afinação | concluída (primeira hipótese de arquitetura) | `docs/03_PLANO_METODO.md` |
| Tarefa H4 (NORMAL, AMD, DR) | concluída, tarefa principal | `docs/04_TAREFA_H4.md` |
| Modelo final, interpretabilidade e protótipo | em curso | `docs/03_PLANO_METODO.md`, `docs/PROTOTYPE_SPEC.md` |

## Estrutura

```
tese-octa500/
├── notebooks/            análise exploratória (executar pela ordem 01 a 05)
├── src/octa500/          módulos da análise exploratória
│   └── modelacao/        dados, folds, modelos, treino, métricas, experiências, afinação, inferência
├── configs/              configurações YAML
│   ├── base.yaml         dados, modalidades, validação cruzada e treino
│   ├── tasks/            tarefas (H1 a H4)
│   ├── models/           modelos (OCTA, OCT, fusão tardia, modelo hierárquico com atenção)
│   └── experiments/      experiências (modelos de referência, atenção, afinação, H4)
├── scripts/              verificação dos dados, figura do pré-processamento, análise das classes raras
├── app/                  protótipo (Gradio)
├── tests/                testes automáticos com dados sintéticos
├── docs/                 decisões, protocolos e resultados de cada fase
├── results/              tabelas, figuras, folds e resultados das experiências
├── run.py                ponto de entrada para correr as experiências
├── requirements.txt      dependências da análise exploratória
├── requirements-modelacao.txt   dependências da modelação (PyTorch, scikit-learn, Optuna, Gradio)
└── requirements-lock.txt versões exatas do ambiente da análise exploratória
```

Ficam fora do Git (ver `.gitignore`): o dataset, o ambiente `.venv`, os pesos dos modelos treinados (`*.pt`),
os logs e as caches.

## Convenções

- Documentação e notebooks em português; código, configurações, relatórios gerados e figuras em inglês.
- Todas as experiências usam os mesmos folds (`results/splits/`) e a regra de decisão de cada experiência é
  definida antes de a correr.

## Dataset

O código procura o dataset na pasta `OCTA-500` ao lado da pasta do projeto. Noutra localização, definir a
variável de ambiente `OCTA500_DATASET`. O dataset original nunca é alterado.

Os caminhos das imagens são lidos do manifesto `results/tables/dataset_OCTA500_organizado.csv` (uma linha por
imagem BMP, 364 600 linhas), criado e validado no notebook 04:

| Coluna | Conteúdo |
|---|---|
| ID | identificador do exame |
| Grupo | 3mm ou 6mm |
| Disease | categoria clínica |
| Age, Sex, OS/OD | idade, sexo e lateralidade |
| Representacao | OCT, OCTA ou uma das seis projeções |
| Caminho | caminho relativo à raiz do dataset, com `/` |

Cada `ID` corresponde a um exame de um olho e, segundo os autores do OCTA-500, a um indivíduo diferente. Na
divisão em treino, validação e teste, todas as imagens de um exame ficam no mesmo subconjunto.

Os exames 10333 e 10388 (3mm, NORMAL) têm as 614 imagens idênticas e idades diferentes nos metadados
(`results/tables/04_exames_duplicados.csv`). O manifesto não foi alterado; o exame 10388 é excluído nas
experiências (`configs/base.yaml`, `data.exclude_ids`).

## Como executar

1. Abrir a pasta do projeto no VS Code e selecionar o interpretador `.venv`.
2. Instalar as dependências da modelação (uma vez):
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   pip install -r requirements-modelacao.txt
   ```
3. Análise exploratória: executar os notebooks pela ordem 01 a 05. O notebook 05 usa a tabela por exame gerada
   no 04. O notebook 03 reutiliza `results/tables/03_cabecalhos_imagens.csv` se corresponder ao inventário atual
   (para forçar nova leitura, `REEXECUTAR_CABECALHOS = True`).
4. Modelação: todas as experiências correm a partir de `run.py`, no terminal ou no separador Run and Debug:
   ```powershell
   python run.py check      # verificar os dados
   python run.py test       # testes automáticos
   python run.py h4         # experiência da tarefa principal
   python run.py --help     # lista de comandos
   ```
   A lista completa de comandos e a correspondência com cada fase estão em `docs/MODELACAO.md`.

## Referência do dataset

Li, M., Huang, K., Xu, Q., Yang, J., Zhang, Y., Ji, Z., Xie, K., Yuan, S., Liu, Q., & Chen, Q. (2024). OCTA-500: A
retinal dataset for optical coherence tomography angiography study. *Medical Image Analysis*, 93, 103092.
https://doi.org/10.1016/j.media.2024.103092
