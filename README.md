# Radar Peçonhento — CNN Evaluation

Repositório de pesquisa e experimentação do [Radar Peçonhento](https://github.com/soapmactavish23/radar-peconhento), dedicado à classificação de grupos de serpentes de importância médica por imagens e à comparação de modelos de aprendizado profundo para inferência móvel online e offline.

Material de apoio ao manuscrito em preparação para o JBCS: *An Evaluation of Online and Offline Deep Learning Architectures for Medically Important Snake Identification in Mobile Applications*.

> **Estado da pesquisa (04/12/2026):** modelos, notebooks e resultados históricos preservados. Auditoria local dos arquivos Keras e TFLite concluída; auditoria da integração móvel e do servidor e avaliação independente com imagens reais pendentes. O dataset original não está atualmente disponível. Não é possível garantir a reprodução integral dos resultados históricos.

## 1. Por onde começar

| Objetivo | Arquivo |
|---|---|
| Consultar a preparação e divisão do dataset | [main.ipynb](notebooks/dataset/main.ipynb) |
| Entender o treinamento padronizado | [training/01_train_eval.ipynb](notebooks/training/01_train_eval.ipynb) |
| Consultar resultados finais históricos e fine-tuning | [evaluation.ipynb](notebooks/evaluation/evaluation.ipynb) |
| Auditar os modelos sem precisar do dataset | [model_audit.ipynb](notebooks/audit/model_audit.ipynb) |
| Entender a conversão para TensorFlow Lite | [scripts/export/export_models.ipynb](notebooks/export/export_models.ipynb) |
| Consultar métricas e gráficos históricos | [artifacts/](artifacts/) |
| Acessar os modelos preservados | [models/](models/) |

## 2. Estrutura do repositório

```text
.
├── notebooks/
│   ├── dataset/       # preparação e experimentos iniciais
│   ├── training/      # pipeline padronizado e MobileNetV3
│   ├── evaluation/    # avaliação histórica e fine-tuning
│   ├── audit/         # auditoria sem dataset
│   ├── export/        # conversão TFLite
│   └── legacy/        # notebooks históricos
├── models/
│   └── legacy/        # checkpoints adicionais
├── artifacts/
│   ├── efficientnetb0/
│   ├── mobilenetv2/
│   ├── mobilenetv3/
│   ├── resnet50/
│   ├── legacy/        # figuras e CSV históricos
│   └── samples/       # imagem de exemplo
├── scripts/
│   ├── dataset/
│   ├── generate_cnn/
│   └── export/        # cópias históricas TFLite
├── README.md
└── requirements.txt
```

Execute a primeira célula de cada notebook para localizar a raiz do repositório. As saídas históricas foram preservadas e podem mostrar caminhos antigos. Os notebooks de treinamento e exportação podem sobrescrever arquivos: execute apenas em cópia de trabalho com backup. Os caminhos foram ajustados, mas a execução integral ainda não foi validada.

## 3. Dataset histórico

Quatro classes de classificação, não quatro espécies individuais: coral, jararaca, cascavel e surucucu. A ordem de saída registrada nos artefatos é `cascavel, coral, jararaca, surucucu`.

| Classe | Treino | Validação | Teste | Total |
|---|---:|---:|---:|---:|
| Coral | 960 | 205 | 207 | 1.372 |
| Jararaca | 960 | 205 | 207 | 1.372 |
| Cascavel | 960 | 205 | 207 | 1.372 |
| Surucucu | 960 | 205 | 207 | 1.372 |
| **Total** | **3.840** | **820** | **828** | **5.488** |

Fonte: saídas preservadas em [main.ipynb](notebooks/dataset/main.ipynb). Divisão por classe com proporções nominais 70/15/15, arredondamento para baixo em treino e validação e restante para teste; seed 42.

Estrutura histórica esperada (não presente no GitHub):

```text
data_fused/
├── raw/
├── raw_balanced/
└── split/
    ├── train/
    ├── val/
    └── test/
```

Cada diretório de imagens contém subpastas por classe. Há scripts para coleta via iNaturalist, GBIF e Wikimedia Commons, além da referência ao [SnakeCLEF 2023](https://ptak.felk.cvut.cz/plants/plants/SnakeCLEF2023/SnakeCLEF2023-train-large_size.tar.gz). A contribuição exata de cada fonte, licenças individuais e identidade dos exemplares ainda precisam ser verificadas.

**Atenção:** não execute os scripts de limpeza, deduplicação ou divisão sobre uma eventual cópia recuperada sem backup. Alguns removem arquivos ou recriam diretórios. A seed não garante reconstrução idêntica sem a lista original de arquivos e sua ordem. Os scripts históricos usam caminhos relativos diferentes; confira o diretório de execução antes de utilizá-los. A verificação SHA-256 detecta duplicatas exatas, não imagens semelhantes ou fotos distintas do mesmo exemplar.

## 4. Modelos principais

| Arquitetura | Entrada RGB | Parâmetros totais | Arquivo Keras | Arquivo TFLite | Tamanho TFLite |
|---|---|---:|---|---|---:|
| EfficientNet-B0 | 224 × 224 × 3 | 4.214.055 | [Keras](models/efficientnetb0.keras) | [FP16](models/efficientnetb0_fp16.tflite) | 8,04 MiB |
| MobileNetV2 fine-tuned | 320 × 320 × 3 | 2.422.468 | [Keras](models/mobilenetv2_320_finetuned.keras) | [FP16](models/mobilenetv2_320_finetuned_fp16.tflite) | 4,58 MiB |
| ResNet50 | 224 × 224 × 3 | 23.850.500 | [Keras](models/resnet50.keras) | [FP16](models/resnet50_fp16.tflite) | 45,34 MiB |

Os três modelos retornam quatro valores. Os arquivos TFLite auditados têm batch alocado 1 e interfaces Float32 de entrada e saída. A versão base [MobileNetV2 224](models/mobilenetv2.keras), com 2.422.468 parâmetros, é um checkpoint distinto. MobileNetV3 e outros checkpoints são experimentos adicionais, não integrantes da comparação principal atual.

### Treinamento documentado

| Parâmetro | Pipeline padronizado (ResNet50 / EfficientNet-B0) | MobileNetV2 320 |
|---|---|---|
| Pesos iniciais | ImageNet | ImageNet |
| Batch | 16 | 16 |
| Otimizador | Adam | Adam |
| Learning rate | 1e-3 | 1e-3; fine-tuning 1e-5 |
| Épocas | Até 20 | 5 + 10 |
| Backbone | Congelado | Congelado inicialmente; últimas 60 camadas elegíveis no refinamento, BatchNorm congelada |
| Classificador | GlobalAveragePooling2D, Dense 128 ReLU, Dropout 0,3, Softmax 4 | Mesmo desenho |
| Loss | Categorical cross-entropy | Categorical cross-entropy |
| Augmentation de treino | Rotação 15°, deslocamentos horizontal/vertical 0,1, flip horizontal | Rotação 20°, zoom 0,15, brilho 0,8–1,2, flip horizontal |

Pipeline padronizado: EarlyStopping em val_loss (patience 5, restauração dos melhores pesos), ReduceLROnPlateau (factor 0,5, patience 2, min_lr 1e-6). Fonte: notebooks de treinamento e avaliação; a proveniência binária exata de cada checkpoint histórico ainda deve ser consolidada.

### Pré-processamento de referência

| Modelo | Transformação |
|---|---|
| EfficientNet-B0 | RGB 0–255; normalização interna |
| MobileNetV2 | RGB normalizado para [-1, 1] |
| ResNet50 | RGB para BGR, subtração das médias ImageNet |

Essas são as transformações documentadas nos notebooks, não uma confirmação da implementação atualmente implantada no Flutter ou no servidor.

## 5. Resultados históricos

Tabela registrada em [evaluation.ipynb](notebooks/evaluation/evaluation.ipynb), com 828 imagens de teste:

| Modelo | Acurácia | Precisão macro | Recall macro | F1 macro | AUC macro OvR |
|---|---:|---:|---:|---:|---:|
| EfficientNet-B0 | 87,44% | 0,8763 | 0,8744 | 0,8750 | 0,9791 |
| ResNet50 | 86,11% | 0,8602 | 0,8611 | 0,8605 | 0,9745 |
| MobileNetV2 320 fine-tuned | 85,63% | 0,8584 | 0,8563 | 0,8558 | 0,9726 |
| MobileNetV2 base | 83,45% | 0,8363 | 0,8345 | 0,8346 | 0,9689 |

**Pendência metodológica:** a célula da tabela configura 224 × 224 para todos os modelos, embora o checkpoint MobileNetV2 refinado auditado exija 320 × 320. Outra célula registra 90,34% para MobileNetV2 a 320 × 320. A inconsistência entre código, saídas históricas e checkpoint precisa ser resolvida; não substituir os resultados automaticamente nem tratar os 85,63% como avaliação validada do arquivo atual.

Os JSON em `artifacts/mobilenetv2/` correspondem ao resultado base de 83,45%, não ao refinado. Algumas figuras ROC históricas foram geradas com flatten das classes (micro-agregação), apesar da descrição macro; distinguir essas figuras do AUC macro OvR calculado separadamente.

## 6. Auditoria técnica dos modelos

Resultados preservados em [model_audit.ipynb](notebooks/audit/model_audit.ipynb). A auditoria não requer o dataset original.

| Modelo TFLite | Tensores Float32 | Tensores Float16 | Tensores Int32 |
|---|---:|---:|---:|
| EfficientNet-B0 | 438 | 170 | 63 |
| MobileNetV2 320 | 215 | 108 | 4 |
| ResNet50 | 241 | 110 | 5 |

Conversão documentada: `TFLiteConverter.from_keras_model`, `Optimize.DEFAULT` e `supported_types = [tf.float16]`. A presença de Float16 não implica execução integral em FP16.

### Concordância preliminar Keras × TFLite

20 entradas sintéticas por par de modelos, gerador NumPy com seed 42, pré-processamento específico por arquitetura. Comparação da classe argmax e da diferença absoluta máxima entre as quatro saídas.

| Modelo | Média das diferenças máximas | Maior diferença | Concordância |
|---|---:|---:|---:|
| EfficientNet-B0 | 0,00111126 | 0,00292504 | 20/20 |
| MobileNetV2 320 | 0,00000571 | 0,00001236 | 20/20 |
| ResNet50 | 0,00113398 | 0,00192726 | 20/20 |

Total: 60 comparações, sem divergência de argmax. Isso é uma verificação numérica preliminar, não acurácia em serpentes, equivalência geral ou validação clínica. A avaliação em imagens reais permanece necessária.

## 7. Ambiente e execução

Recomendação para reproduzir a auditoria local: Python 3.11 e as versões fixadas em [requirements.txt](requirements.txt), incluindo TensorFlow/Keras 2.15.0 e NumPy 1.26.4.

Windows (PowerShell), na raiz do repositório:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyterlab
```

Linux/macOS, com Python 3.11 disponível (compatibilidade das dependências com a plataforma deve ser verificada):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

No PyCharm, selecione o interpretador existente em `.venv/Scripts/python.exe` no Windows ou `.venv/bin/python` em Linux/macOS. Abra `notebooks/audit/model_audit.ipynb`, selecione esse ambiente como kernel e execute as células em ordem. Não é necessário executar os notebooks de treinamento para a auditoria.

## 8. Integração com o Radar Peçonhento

- [Monorepositório principal](https://github.com/soapmactavish23/radar-peconhento)
- [Aplicativo Flutter](https://github.com/soapmactavish23/radar_peconhento_mobile) — inferência offline
- [API Python](https://github.com/soapmactavish23/venomous-ia-api) — inferência remota
- [API Spring Boot](https://github.com/soapmactavish23/venomous-radar-api) — integração de serviços

Alguns repositórios são privados. A correspondência dos arquivos implantados com os checkpoints deste repositório deve ser verificada por hash e configuração de entrada antes dos experimentos comparativos.

## 9. Próximas etapas da pesquisa

- [x] Recuperar distribuição histórica e parâmetros documentados.
- [x] Identificar modelos e dimensões de entrada/saída.
- [x] Confirmar tamanhos e presença de tensores FP16.
- [x] Executar verificação sintética Keras × TFLite.
- [ ] Auditar pré-processamento e arquivos do Flutter e da API Python.
- [ ] Consolidar proveniência dos checkpoints e divergência histórica MobileNetV2.
- [ ] Recuperar dataset original, se possível, ou documentar sua indisponibilidade.
- [ ] Preparar conjunto independente de imagens reais com rótulos e procedência verificáveis.
- [ ] Avaliar concordância, acurácia e latência online/offline sob protocolo comum.
- [ ] Atualizar o manuscrito com resultados, limitações e informações de reprodutibilidade.

## 10. Escopo e limitações

Pesquisa experimental de classificação de imagens em quatro grupos de serpentes. Não é um instrumento de diagnóstico clínico, identificação taxonômica definitiva ou orientação para manipular animais. Resultados históricos não foram reexecutados nesta auditoria. Não confundir concordância de modelos com desempenho clínico.

Preserve os checkpoints, notebooks com saídas e artefatos originais; registre versões, hashes, procedência das imagens e configurações em futuras avaliações.
