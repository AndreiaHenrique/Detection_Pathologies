# Guia da modelação

Como correr cada etapa da modelação e onde ficam os resultados. As decisões e os resultados de cada etapa estão
nos documentos `01_DECISAO_TAREFA.md`, `02_PREPROCESSAMENTO.md`, `03_PLANO_METODO.md` e `04_TAREFA_H4.md`.

O código da modelação está em `src/octa500/modelacao/`. Os caminhos das imagens são lidos do manifesto
`results/tables/dataset_OCTA500_organizado.csv` e o dataset é localizado da mesma forma que na análise
exploratória (`OCTA500_DATASET` ou a pasta `OCTA-500` ao lado do projeto).

## Organização

```
configs/base.yaml                 dados, modalidades, validação cruzada, treino, exclusão do exame 10388
configs/tasks/                    h1_binary, h2_grouped, h3_multiclass, h4a_common, h4b_amd_cnv
configs/models/                   octa_only, oct_only, late_fusion, hierarchical
configs/pilot.yaml                estudo piloto: tarefas, modelos, critérios e pesos
configs/preproc_ablation.yaml     ablação do pré-processamento: etapas, opções e regra de decisão
configs/experiments/              h3_baselines, h3_attention, h3_tuning, h4a_common, h4b_amd_cnv
src/octa500/modelacao/            dataset, splits, models, train, metrics, pilot, preproc_ablation,
                                  experiments, tuning, inference
scripts/check_data_modelacao.py   verificação dos dados
scripts/figura_preprocessamento.py  figura de verificação e verificação do recorte da retina
scripts/analise_classes_raras.py  efeito das classes raras nas classes comuns
scripts/make_dummy_data.py        dados sintéticos para os testes
tests/test_modelacao.py           testes automáticos
app/app.py                        protótipo
results/splits/                   folds de cada tarefa
```

## Instalação

No terminal do VS Code, com o ambiente `.venv` ativo:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # GPU NVIDIA (ou /whl/cpu)
pip install -r requirements-modelacao.txt
```

## Comandos

Todas as etapas correm a partir de `run.py`, que usa sempre o Python do `.venv` do projeto. Os mesmos comandos
estão no separador Run and Debug do VS Code (`.vscode/launch.json`).

| Comando | Etapa | Resultados |
|---|---|---|
| `python run.py gpu` | verificar se a GPU está disponível | |
| `python run.py check` | verificar os dados (manifesto e imagens) | |
| `python run.py test` | testes automáticos | |
| `python run.py pilot` | estudo piloto de seleção da tarefa | `results/experiments/pilot/` |
| `python run.py figure` | figura de verificação do pré-processamento | `results/figures/06_*`, `results/tables/06_*` |
| `python run.py ablation` | ablação do pré-processamento | `results/preproc_ablation/` |
| `python run.py baselines` | modelos de referência H3 | `results/h3_baselines/` |
| `python run.py attention` | ablação da atenção H3 | `results/h3_attention/` |
| `python run.py tune` | afinação com Optuna e avaliação final | `results/h3_tuning/`, `results/figures/07_*` |
| `python run.py h4` | tarefas H4a e H4b e efeito das classes raras | `results/h4a_common/`, `results/h4b_amd_cnv/`, `results/h4_rare_class_effect/` |
| `python run.py experiment --config <ficheiro>` | qualquer experiência definida em `configs/experiments/` | `results/<nome>/` |
| `python run.py train --task <tarefa> --model <modelo>` | treino isolado com validação cruzada | `results/experiments/` |
| `python run.py app --checkpoint <ficheiro .pt>` | protótipo | |

As experiências longas podem ser retomadas: ao correr de novo o mesmo comando, o que já terminou é reaproveitado.
A opção `--report-only` refaz apenas as tabelas e os relatórios. Cada execução guarda o output em `logs/`.

## Notas

- `train.seed` muda a inicialização, o aumento de dados e a ordem dos lotes; `cv.seed` mantém os folds fixos.
- Decisões da análise exploratória aplicadas na modelação: exclusão do exame 10388; divisão por exame,
  estratificada por classe (e por grupo quando a tarefa usa 3mm e 6mm); métricas equilibradas e por classe.
- Na H1 (3mm e 6mm), o grupo de aquisição sozinho dá uma exatidão equilibrada de 0,74 (notebook 05). Por isso, os
  resultados da H1 são também apresentados por grupo.
