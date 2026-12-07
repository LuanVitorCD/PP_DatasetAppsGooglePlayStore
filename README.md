<div align="center">

# Análise de Saturação na Google Play Store
### Paralelismo com NVIDIA CUDA C

![CUDA](https://img.shields.io/badge/CUDA-C-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Colab](https://img.shields.io/badge/Google-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/status-aceito-2ea44f?style=for-the-badge)

| Speedup Total | Speedup (Só Cálculo) | Ganho do Balanceamento | Validação vs CPU |
|:---:|:---:|:---:|:---:|
| **157,67x** | **230,80x** | **357,42x** | **0 divergências** |

---

**ADR: Aplicação C c/ paralelismo CUDA usando dataset real**

</div>


## Status
Aceito

## Data
2026-12-06

## Contexto
Como parte do trabalho 2 da matéria de Programação Paralela, esse programa utilizará a linguagem de programação C, com paralelismo usando a tecnologia CUDA em uma máquina no Google Colab com GPU T4, com intuito de analisar um dataset de aplicativos do Google Play Store.

## Decisão
Decidimos utilizar a linguagem C para aproveitar os ensinamentos já passados em aula e tecnologia CUDA, deixando para realizar a execução em nuvem com o Google Colab, por conta da familiaridade do grupo com Nvidia e interesse pelo potencial extremo de speedup, como visto e discutido em aula, para paralelizar processos.

Por questões de simplicidade, será utilizado, inicialmente, somente a branch "main" para agilizar a codificação, com mais branches sendo criadas se o grupo ver necessidade e com tanto os scripts ".cu" quanto o Jupyter notebook ".ipynb" no repositório para caso queira rodar em uma máquina com GPU Nvidia ou Google Colab.

## Consequências

**Positivo:**
* Capacidade de executar milhares de threads simultaneamente nos núcleos CUDA;
* Excelente performance que pode ultrapassar o que era possível só com CPU;
* Acessibilidade ao hardware e execução dos scripts via nuvem;
* Tem uma excelente documentação oficial.

**Negativo:**
* Código CUDA é proprietário e só executa em GPUs da Nvidia;
* Exige alocação explícita e cópia manual de dados entre o Host (CPU) e o Device (GPU) que pode piorar o tempo (*overhead*) em caso de dataset menor;
* Ambiente nuvem sujeito aos limites de tempo de sessão e disponibilidade de GPU do Google Colab.

## Conformidade
* O repositório deverá ser público;
* A aplicação deverá ser devidamente documentada;
* Manter a etiqueta de *clean code*;
* Cada commit deverá seguir *conventional commits*;
* Caso sejam criadas novas branches, as mesmas deverão ser nomeadas também seguindo *conventional commits*;
* Ao término, o código precisa estar testado e funcional.

## Notas
* **Autores:** Henrique Luan Fritz, Luan Vitor Casali Dallabrida e Lucas Pannebecker Sckenal
* **Versão:** 0.1
* **Changelog:**
  * 0.1: Versão inicialmente proposta

---

## Metodologia e Resultados Obtidos

Após a limpeza de registros inválidos e duplicados do dataset bruto, a aplicação analisa **8.886 aplicativos válidos distribuídos em 33 categorias**. O índice de saturação de mercado de cada aplicativo é calculado por meio de Estimativa de Densidade por Kernel Gaussiano (KDE) sobre 5 características normalizadas (`Rating`, `Reviews`, `Size`, `Installs` e `Price`), comparando cada aplicativo com todos os demais da mesma categoria ($O(N^2)$ por categoria, totalizando 5.898.990 pares).

Para demonstrar o impacto do particionamento de carga (*load balancing*) em GPU, comparamos a versão sequencial de referência com duas estratégias em CUDA na **Tesla T4** (média de 5 repetições sobre `dados_playstore.txt`):
* **GPU Desbalanceada (`app_paralelo_desbalanceado.cu`):** 1 thread por categoria (33 threads ativas), mantida como contraexemplo, onde a categoria `FAMILY` (1.717 apps) concentra sozinha 2.948.089 pares (49,98% de toda a carga).
* **GPU Balanceada (`app_paralelo.cu`):** 1 thread por aplicativo (8.886 threads ativas), distribuindo os cálculos uniformemente entre os núcleos CUDA.

| Versão | Threads Ativas | H2D (ms) | Cálculo GPU (ms) | D2H (ms) | Total (ms) | Speedup vs CPU |
|:---|---:|---:|---:|---:|---:|---:|
| CPU Sequencial (`app_sequencial.cu`) | 1 (CPU) | — | — | — | 73,863 | 1,00x |
| GPU Desbalanceada (`app_paralelo_desbalanceado.cu`) | 33 | 0,098 | 167,116 | 0,059 | 167,273 | 0,44x |
| **GPU Balanceada (`app_paralelo.cu`)** | **8.886** | **0,116** | **0,320** | **0,033** | **0,468** | **157,67x** |

> **Nota sobre Eficiência e Superlinearidade:** Na estratégia balanceada, a eficiência de ocupação da grade atingiu **99,17%** (`8.886 / 8.960` threads ativas), ficando próxima do limite linear ideal (`1`) e sem ocorrência de superlinearidade (`E > 1`), devido ao overhead das cópias PCIe (H2D/D2H) e da sincronização da grade.

---

## Estrutura do Projeto

```text
PP_DatasetAppsGooglePlayStore
 ┣ /assets
 ┣ /docs
 ┣ /utils
 ┃ ┗ preparar_dados.py            # Script Python para limpar e gerar dados_playstore.txt localmente
 ┣ app_sequencial.cu              # Versão sequencial de referência (CPU)
 ┣ app_paralelo.cu                # Versão paralela balanceada (1 thread por app)
 ┣ app_paralelo_desbalanceado.cu  # Versão paralela desbalanceada (1 thread por categoria)
 ┣ app_completo.ipynb             # Notebook completo para execução no Google Colab
 ┣ dataset.zip                    # Dataset original compactado (googleplaystore.csv)
 ┗ README.md
```

## Preparação dos Dados
O dataset original (`googleplaystore.csv`) está compactado em `dataset.zip`. Antes de executar os códigos em C/CUDA, o notebook realiza a limpeza de registros inválidos/duplicados, normaliza as 5 características entre 0 e 1 e gera o arquivo `dados_playstore.txt` no formato:

```
N NUM_CATS
NOME_CATEGORIA inicio fim
cat_id f0 f1 f2 f3 f4
```

Caso `dados_playstore.txt` não esteja presente no diretório, os três programas geram automaticamente dados simulados reproduzíveis (`srand(42)`) preservando as proporções reais das 33 categorias.

## Como Executar

### No Google Colab (recomendado)
1. Abra o `.ipynb` no Google Colab e faça o upload do `googleplaystore.csv` para `/content`;
2. Ative a GPU em **Ambiente de execução → Alterar o tipo de ambiente → T4 GPU**;
3. Execute as células sequencialmente. O `app_sequencial` deve rodar primeiro para gerar o arquivo `referencia_cpu.txt` usado no cálculo de speedup e na validação numérica.

### Pelo terminal (Linux com GPU NVIDIA)

Para usar o dataset real localmente, extraia o dataset.zip (deixando o `googleplaystore.csv` na raiz do projeto ou dentro de uma pasta dataset/) e gere o dados_playstore.txt com Python (pandas e numpy):

```bash
# Preparar o dataset real (opcional — sem ele, os códigos usam dados simulados)
python3 utils/preparar_dados.py

# Compilar e executar a versão sequencial (gera referencia_cpu.txt)
nvcc -O3 -arch=sm_75 app_sequencial.cu -o app_sequencial
./app_sequencial

# Compilar e executar a versão paralela desbalanceada
nvcc -O3 -arch=sm_75 app_paralelo_desbalanceado.cu -o app_paralelo_desbalanceado
./app_paralelo_desbalanceado

# Compilar e executar a versão paralela
nvcc -O3 -arch=sm_75 app_paralelo.cu -o app_paralelo
./app_paralelo
```

**Parâmetros opcionais via linha de comando:**

```bash
./app_sequencial                [arquivo|simulado] [multiplicador] [repeticoes]
./app_paralelo_desbalanceado    [arquivo|simulado] [multiplicador] [threads_por_bloco] [repeticoes]
./app_paralelo                  [arquivo|simulado] [multiplicador] [threads_por_bloco] [repeticoes]

# Exemplo: dataset 4x maior, 512 threads por bloco, 10 repetições
./app_sequencial             simulado 4 10
./app_paralelo_desbalanceado simulado 4 512 10
./app_paralelo               simulado 4 512 10
```

### Referências

L. Gupta, "Google Play Store Apps," Feb 2019. [Online]. Available: https://www.kaggle.com/lava18/google-play-store-apps

<div align="center">

---

<sub>Feito para a disciplina de Programação Paralela · CUDA C · Tesla T4</sub>

</div>
