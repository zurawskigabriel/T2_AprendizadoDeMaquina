# Detecção de Discurso de Ódio em Português Brasileiro usando BERT

Este projeto implementa modelos de classificação de texto baseados em BERT para detecção de discurso de ódio e toxicidade em português brasileiro. O trabalho utiliza dois datasets anotados por especialistas: **HateBR** e **ToLD-Br**, com implementações para classificação binária e multilabel.

## 🎯 Descrição do Projeto

Este projeto acadêmico tem como objetivo desenvolver e avaliar modelos de aprendizado de máquina para a detecção automática de discurso de ódio em comentários e tweets em português brasileiro. O trabalho abrange:

- **Pré-processamento e tratamento** de datasets de toxicidade
- **Análise exploratória** dos dados e distribuição de classes
- **Treinamento de modelos BERT** (BERTweet-BR) para classificação
- **Avaliação de desempenho** em diferentes configurações
- **Inferência** em novos textos

### Configurações Implementadas

1. **Classificação Binária (ToLD-Br)**: Tóxico vs. Não-Tóxico
2. **Classificação Binária (HateBR)**: Discurso de Ódio vs. Não-Ódio
3. **Classificação Multilabel (ToLD-Br)**: 6 categorias simultâneas
   - Homofobia
   - Conteúdo Obsceno
   - Insulto
   - Racismo
   - Misoginia
   - Xenofobia

## 📊 Datasets

### HateBR

- **Tamanho**: 7.000 comentários do Instagram
- **Fonte**: Comentários em posts de políticos brasileiros
- **Anotação**: 3 anotadores especialistas por comentário
- **Classes**: Binária (Discurso de Ódio vs. Não-Ódio)
- **Licença**: Apache 2.0
- **Referência**: [HateBR Paper (LREC 2022)](https://aclanthology.org/2022.lrec-1.777/)

### ToLD-Br

- **Tamanho**: 21.000 tweets
- **Fonte**: Tweets coletados de usuários brasileiros
- **Anotação**: 42 anotadores selecionados por diversidade demográfica
- **Classes**: 6 categorias de toxicidade (multilabel)
- **Licença**: CC BY-SA 4.0
- **Referência**: [ToLD-Br Paper (arXiv)](https://arxiv.org/abs/2010.04543)

## 📁 Estrutura do Projeto

```
T2_AprendizadoDeMaquina/
├── TreinamentoBert/
│   ├── 1_Tratamento.ipynb                              # Pré-processamento dos dados
│   ├── 2_AnáliseExploratória.ipynb                     # Análise e visualização dos dados
│   ├── 3_TreinamentoEAvaliaçãoDosModelosColab.ipynb    # Treinamento dos modelos BERT
│   ├── 4_Inferência.ipynb                              # Inferência em novos textos
│   ├── Corpora/                                        # Datasets originais
│   │   ├── HateBr/
│   │   │   ├── HateBR.csv
│   │   │   └── README.md
│   │   └── ToldBr/
│   │       ├── ToldBr.csv
│   │       ├── ptbr_train_1annotator.csv
│   │       ├── ptbr_validation_1annotator.csv
│   │       ├── ptbr_test_1annotator.csv
│   │       └── README.md
│   ├── Corpora Tratados/                               # Datasets processados
│   │   ├── hatebr.csv
│   │   ├── hatebr_Train.csv
│   │   ├── hatebr_Validation.csv
│   │   ├── hatebr_Test.csv
│   │   ├── toldbrBinary.csv
│   │   ├── toldbrBinary_Train.csv
│   │   ├── toldbrBinary_Validation.csv
│   │   ├── toldbrBinary_Test.csv
│   │   ├── toldbrMultilabel.csv
│   │   ├── toldbrMultilabel_Train.csv
│   │   ├── toldbrMultilabel_Validation.csv
│   │   └── toldbrMultilabel_Test.csv
│   ├── Modelos Gerados/                                # Modelos treinados (checkpoints)
│   └── Plots/                                          # Visualizações geradas
│       ├── hatebrDistribuicaoClasses.html
│       ├── hatebrComprimentoTextos.html
│       ├── toldbrDistribuicaoClasses.html
│       ├── toldbrComprimentoTextos.html
│       └── Gráficos de Perda do BERT/
└── README.md
```

## 🔧 Requisitos

### Dependências Principais

```
python>=3.8
torch>=2.0.0
transformers>=4.30.0
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
plotly>=5.14.0
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0
nltk>=3.8.0
```

### Dependências Adicionais (para Google Colab)

```
emoji==0.6.0
bitsandbytes
skmultilearn
```

### Hardware Recomendado

- **GPU**: NVIDIA com pelo menos 8GB VRAM (para treinamento)
- **RAM**: 16GB ou mais
- **Armazenamento**: 10GB livres

## 🚀 Instalação

### 1. Clonar o Repositório

```bash
git clone https://github.com/zurawskigabriel/T2_AprendizadoDeMaquina.git
cd T2_AprendizadoDeMaquina/TreinamentoBert
```

### 2. Criar Ambiente Virtual

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows
```

### 3. Instalar Dependências

```bash
pip install torch transformers pandas numpy scikit-learn plotly matplotlib seaborn tqdm nltk skmultilearn
```

### 4. Baixar Recursos do NLTK

```python
import nltk
nltk.download('stopwords')
```

## 💻 Uso

### 1. Pré-processamento dos Dados

Execute o notebook `1_Tratamento.ipynb` para processar os datasets brutos:

- Carrega os datasets HateBR e ToLD-Br
- Cria versões binárias e multilabel
- Divide em conjuntos de treino, validação e teste (80/10/10)
- Salva os datasets tratados em `Corpora Tratados/`

### 2. Análise Exploratória

Execute o notebook `2_AnáliseExploratória.ipynb` para visualizar:

- Distribuição de classes
- Comprimento dos textos
- Palavras mais frequentes por categoria
- Estatísticas descritivas

### 3. Treinamento

Execute o notebook `3_TreinamentoEAvaliaçãoDosModelosColab.ipynb`:

#### Configuração do Modelo

```python
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = 'melll-uff/bertweetbr'
MAX_LEN = 128
NUM_EPOCHS = 15
BATCH_SIZE = 16
```

#### Para Classificação Binária

```python
textosDeTreino = hatebr_Treino['text'].values
categoriasDeTreino = hatebr_Treino['label'].values
nomeDoTreinamento = "Hatebr Binario - BertweetBr"
nomeDaPastaDeExportacao = "modelo_bertweetbr_hatebr_binario"

modelo = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
```

#### Para Classificação Multilabel

```python
NUM_LABELS = 6  # Para ToLD-Br
modelo = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    problem_type="multi_label_classification"
)
```

O notebook automaticamente:
- Salva o melhor modelo baseado na perda de validação
- Gera gráficos de perda ao longo do treinamento
- Exibe métricas de avaliação no conjunto de teste

### 4. Inferência

Execute o notebook `4_Inferência.ipynb` para classificar novos textos:

```python
# Configurar o modelo
MODEL_ID = "seu_usuario/seu_modelo"  # ID do modelo no Hugging Face ou caminho local

# Carregar modelo
tokenizador = AutoTokenizer.from_pretrained(MODEL_ID)
modelo = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

# Fazer predição
texto = "Exemplo de texto para classificar"
resultado = inferir_texto(texto, mostrar_detalhes=True)
```

## 📓 Notebooks

### 1_Tratamento.ipynb

**Objetivo**: Preparar e dividir os datasets para treinamento

**Principais Operações**:
- Carregamento dos datasets HateBR e ToLD-Br
- Criação de versão binária do ToLD-Br (qualquer categoria ≥ 1 = tóxico)
- Criação de versão multilabel do ToLD-Br (6 categorias binárias)
- Divisão estratificada em treino (80%), validação (10%) e teste (10%)
- Exportação dos datasets processados

**Saídas**:
- 12 arquivos CSV em `Corpora Tratados/`

### 2_AnáliseExploratória.ipynb

**Objetivo**: Análise estatística e visual dos datasets

**Principais Análises**:
- Distribuição de classes (gráficos de barras)
- Estatísticas de comprimento dos textos (histogramas)
- Palavras mais frequentes por categoria (tabelas)
- Análise de balanceamento das classes

**Saídas**:
- Gráficos HTML interativos em `Plots/`
- Estatísticas impressas no console

### 3_TreinamentoEAvaliaçãoDosModelosColab.ipynb

**Objetivo**: Treinar e avaliar modelos BERT

**Funcionalidades**:
- Suporte para classificação binária e multilabel
- Tokenização e preparação dos dados
- Loop de treinamento com salvamento do melhor modelo
- Visualização de curvas de perda
- Avaliação detalhada com métricas (F1, Precision, Recall)
- Relatórios de classificação

**Modelos Suportados**:
- BERTweet-BR (`melll-uff/bertweetbr`)
- BERT Português (`neuralmind/bert-base-portuguese-cased`)

**Saídas**:
- Checkpoints dos modelos em `Modelos Gerados/`
- Gráficos de perda em HTML
- Métricas de avaliação

### 4_Inferência.ipynb

**Objetivo**: Usar modelos treinados para classificar novos textos

**Funcionalidades**:
- Carregamento de modelos do Hugging Face ou local
- Inferência em texto único ou múltiplos textos
- Exibição de probabilidades por classe
- Suporte para modelos binários e multilabel

**Uso**:
```python
# Texto único
texto = "Exemplo de texto ofensivo"
resultado = inferir_texto(texto)

# Múltiplos textos
textos = ["Texto 1", "Texto 2", "Texto 3"]
for texto in textos:
    inferir_texto(texto)
```

## 🏆 Modelos Treinados

Os modelos foram treinados usando o BERTweet-BR, um modelo BERT especializado em tweets em português brasileiro.

### Configurações de Treinamento

| Parâmetro | Valor |
|-----------|-------|
| Modelo Base | `melll-uff/bertweetbr` |
| Max Sequence Length | 128 |
| Batch Size | 16 |
| Épocas | 15 |
| Learning Rate | 2e-5 |
| Otimizador | AdamW |
| Scheduler | Linear with warmup (500 steps) |
| Gradient Clipping | 1.0 |

### Modelos Disponíveis

1. **HateBR Binário**: Classificação de discurso de ódio
2. **ToLD-Br Binário**: Classificação de toxicidade
3. **ToLD-Br Multilabel**: Classificação em 6 categorias

## 📄 Licença

Este projeto é licenciado para fins acadêmicos. Os datasets utilizados possuem suas próprias licenças:

- **HateBR**: Apache 2.0
- **ToLD-Br**: CC BY-SA 4.0

## 📚 Referências

### Datasets

**HateBR:**
```bibtex
@inproceedings{vargas2022hatebr,
    title = "{H}ate{BR}: A Large Expert Annotated Corpus of {B}razilian {I}nstagram Comments for Offensive Language and Hate Speech Detection",
    author = "Vargas, Francielle and Carvalho, Isabelle and de G{\'o}es, Fabiana Rodrigues and Pardo, Thiago and Benevenuto, Fabr{\'\i}cio",
    booktitle = "Proceedings of the Thirteenth Language Resources and Evaluation Conference",
    year = "2022",
    address = "Marseille, France",
    publisher = "European Language Resources Association",
    url = "https://aclanthology.org/2022.lrec-1.777"
}
```

**ToLD-Br:**
```bibtex
@article{leite2020toxic,
    title={Toxic Language Detection in Social Media for Brazilian Portuguese: New Dataset and Multilingual Analysis},
    author={Leite, Jo{\~a}o Augusto and Silva, Diego F. and Bontcheva, Kalina and Scarton, Carolina},
    journal={arXiv preprint arXiv:2010.04543},
    year={2020}
}
```

### Modelo Base

**BERTweet-BR:**
```bibtex
@inproceedings{lopes2021bertweetbr,
    title={BERTweet.BR: A large pretrained language model for Portuguese tweets},
    author={Lopes, Helena de Medeiros and Oliveira, Lucas and Ferreira, Yuri and Oliveira, Tiago},
    booktitle={Proceedings of the 16th Iberian Conference on Information Systems and Technologies (CISTI)},
    year={2021}
}
```
