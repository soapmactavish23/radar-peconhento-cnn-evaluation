# Radar Peçonhento – CNN Evaluation

Este repositório contém o pipeline experimental utilizado no artigo submetido ao SBCAS para avaliação de modelos de redes neurais convolucionais (CNN) aplicados à identificação de serpentes brasileiras a partir de imagens.

O objetivo do estudo é comparar arquiteturas leves visando uso em dispositivos móveis, utilizando métricas científicas padronizadas.

### 🎯 Objetivo Científico

Avaliar empiricamente o desempenho de arquiteturas CNN leves na classificação de quatro espécies de serpentes brasileiras:

- Coral

- Jararaca

- Cascavel

- Surucucu

A análise considera:

- Precisão, Revocação e F1-score por classe

- Matriz de confusão

- Curvas de treinamento

- Impacto computacional (tempo de inferência e tamanho do modelo)

### 🗂️ Estrutura do Projeto

````
data/
  raw/
    coral/
    jararaca/
    cascavel/
    surucucu/

  split/
    train/
    val/
    test/

scripts/
  split_dataset.py
  dataset_stats.py
  check_leakage.py
  check_leakage_by_hash.py
  train_mobilenetv2.py
  evaluate.py

models/
cnn_snake_evaluation.ipynb
requirements.txt
````

### 🔧 Configuração do Ambiente

````
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
````

### 📦 Organização do Dataset

As imagens brutas devem ser organizadas em:

````
data/raw/coral
data/raw/jararaca
data/raw/cascavel
data/raw/surucucu
````

### 🔁 Divisão do Dataset (70/15/15)

````
python scripts/split_dataset.py
````

### 🔍 Validação de Vazamento de Dados

Por nome de arquivo

````
python scripts/check_leakage.py
````

Por hash SHA256
````
python scripts/check_leakage_by_hash.py
````

Esses passos asseguram que nenhuma imagem duplicada esteja presente em múltiplos conjuntos.

### 📊 Estatísticas do Dataset

````
python scripts/dataset_stats.py
````

Gera a tabela utilizada na seção de Metodologia do artigo.

### 🧠 Treinamento do Modelo

````
python scripts/train_mobilenetv2.py
````

### 📈 Avaliação Experimental

````
python scripts/evaluate.py
````

Gera:

- Relatório de precisão, revocação e F1-score por classe
- Matriz de confusão

Esses resultados são utilizados diretamente na seção Avaliação Experimental do artigo.

### 📓 Notebook Reprodutível

O notebook cnn_snake_evaluation.ipynb documenta todas as etapas de forma interativa, permitindo reexecução integral dos experimentos.

### 📄 Relação com o Artigo

Este repositório constitui o material suplementar do artigo submetido ao SBCAS, permitindo a reprodução integral dos resultados apresentados.

### Dataset

[Acesso ao dataset](https://ptak.felk.cvut.cz/plants/plants/SnakeCLEF2023/SnakeCLEF2023-train-large_size.tar.gz)