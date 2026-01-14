# Radar Peçonhento – CNN Evaluation

Este repositório contém os experimentos científicos para avaliação de arquiteturas de redes neurais convolucionais aplicadas à identificação de serpentes brasileiras (coral, jararaca, cascavel e surucucu), com foco em reprodutibilidade e comparação entre modelos leves para uso em dispositivos móveis.

## Estrutura do projeto

radar-peconhento-cnn-evaluation/
 ├─ data/
 │   ├─ raw/
 │   │   ├─ coral/
 │   │   ├─ jararaca/
 │   │   ├─ cascavel/
 │   │   └─ surucucu/
 │   └─ split/
 │       ├─ train/
 │       ├─ val/
 │       └─ test/
 ├─ scripts/
 │   ├─ split_dataset.py
 │   ├─ check_leakage.py
 │   ├─ check_leakage_by_hash.py
 │   └─ dataset_stats.py
 └─ train_mobilenet.py

## Dataset split (70/15/15)

## Dataset split (70/15/15)

Resultado da execução do script `scripts/split_dataset.py`:

```text
[coral] total=90 train=62 val=13 test=15
[jararaca] total=192 train=134 val=28 test=30
[cascavel] total=364 train=254 val=54 test=56
[surucucu] total=192 train=134 val=28 test=30
```

Split concluído em data/split

## Estatísticas do dataset

| Classe   | Train | Val | Test | Total |
|----------|------:|----:|-----:|------:|
| Coral    | 62    | 13  | 15   | 90    |
| Jararaca | 134   | 28  | 30   | 192   |
| Cascavel | 254   | 54  | 56   | 364   |
| Surucucu | 134   | 28  | 30   | 192   |
| **Total**| **584** | **123** | **131** | **838** |


Total geral: 838 imagens

Observação: dataset desbalanceado com predominância da classe cascavel.

## Verificação de vazamento por nome de arquivo

Leak train-val: 39
Leak train-test: 43
Leak val-test: 5

Exemplo de nome repetido: 170930970.jpeg

Esta verificação considera apenas o nome do arquivo, podendo gerar falsos positivos.

## Verificação de vazamento por hash do conteúdo

O script check_leakage_by_hash.py compara os arquivos usando SHA256 para garantir que não existem imagens idênticas em diferentes conjuntos.

## Próximos passos

- Treinamento do MobileNetV2
- Avaliação com matriz de confusão, precisão, revocação e F1-score
- Comparação com outras arquiteturas
