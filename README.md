<div align="center">

# 🌊 Blue Ocean na Play Store
### Mapa de Saturação de Mercado com CUDA C

**ADR · Aplicação em CUDA C com paralelismo em GPU usando dataset real**

![CUDA](https://img.shields.io/badge/CUDA-C-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-Tesla%20T4-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Colab](https://img.shields.io/badge/Google-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/status-aceito-2ea44f?style=for-the-badge)

| Speedup total | Speedup só do cálculo | Ganho do balanceamento | Validação |
|:---:|:---:|:---:|:---:|
| **164x** | **271x** | **1.018x** | **100% correto** |

</div>

---

## Status
**Aceito**

## Data
2026-11-29

---

## Contexto

Este programa é o trabalho 2 da matéria de Programação Paralela. Ele foi escrito em **CUDA C** e roda numa **GPU NVIDIA Tesla T4** no **Google Colab**. O objetivo é analisar o dataset real da **Google Play Store** (`googleplaystore.csv`) e encontrar oportunidades de mercado: os *Blue Oceans*, nichos onde há poucos apps parecidos, em oposição aos *Red Oceans*, onde a concorrência é saturada.

Cada aplicativo é descrito por **5 características normalizadas**. A saturação de um app é calculada por uma **estimativa de densidade com kernel gaussiano (KDE)**, comparando o app com todos os outros da mesma categoria:

$$
\text{sat}(i) = \sum_{j \,\in\, \text{categoria}(i)} \exp\left(-\frac{\lVert x_i - x_j \rVert^2}{2\sigma^2}\right), \qquad \sigma = 0{,}25
$$

O custo é **O(N²) por categoria**. O desafio de paralelismo vem do próprio dataset, porque as categorias têm tamanhos muito diferentes:

| Categoria | Apps | Comparações (N²) | % do trabalho total |
|:---|---:|---:|---:|
| **FAMILY** (maior) | 1.747 | 3.052.009 | **50,06%** |
| **BEAUTY** (menor) | 42 | 1.764 | 0,03% |
| **Total · 33 categorias** | **8.949** | **6.096.301** | 100% |

> **A maior categoria exige 1.730x mais comparações que a menor.** Sozinha, ela responde por metade de todo o trabalho. Uma divisão ingênua do trabalho deixaria uma única thread carregando o programa inteiro.

---

## Decisão

Decidimos usar **CUDA C**, aproveitando a base em C do trabalho anterior, e executar na **Tesla T4 do Google Colab**, que oferece GPU NVIDIA sem precisar de hardware próprio.

A decisão central é a **forma de dividir o trabalho entre as threads**. Implementamos duas versões para comparar:

```mermaid
flowchart LR
    D[("8.949 apps<br/>33 categorias")] --> A
    D --> B

    subgraph A["❌ GPU Desbalanceada (DESB)"]
        direction TB
        A1["1 thread por categoria"] --> A2["33 threads ativas<br/>223 ociosas (87%)"]
        A2 --> A3["1 thread faz 50% do trabalho"]
    end

    subgraph B["✅ GPU Balanceada (BAL)"]
        direction TB
        B1["1 thread por aplicativo"] --> B2["8.949 threads ativas<br/>11 ociosas (0,1%)"]
        B2 --> B3["thread mais pesada: 0,03% do trabalho"]
    end
```

A **versão balanceada** (1 thread por app) é a solução adotada. A desbalanceada foi mantida no código **de propósito, como contraexemplo**, para medir o efeito do *load imbalance*.

### Resultados na Tesla T4 (média de 5 execuções)

| Versão | H2D (ms) | GPU (ms) | D2H (ms) | **Total (ms)** | **Speedup** |
|:---|---:|---:|---:|---:|---:|
| CPU Sequencial (SEQ) | — | — | — | 51,323 | 1,00x |
| GPU Desbalanceada (DESB) | 0,087 | 192,711 | 0,053 | 192,851 | 0,27x |
| **GPU Balanceada (BAL)** | 0,094 | **0,189** | 0,030 | **0,313** | **163,90x** |

<sub>H2D = cópia CPU → GPU · GPU = tempo de cálculo · D2H = cópia GPU → CPU</sub>

> **A GPU, sozinha, não garante desempenho.** Mal dividida, ela fica **3,75x mais lenta que a CPU**. Com a mesma GPU e o mesmo cálculo, só a mudança na divisão de carga deixa o programa **1.018x mais rápido**.

### Decisões técnicas de apoio

<details>
<summary><b>1. Apps contíguos por categoria</b> · indexação por <code>cat_inicio</code> e <code>cat_fim</code></summary>

<br>

Os apps de cada categoria ficam em posições seguidas do vetor, e dois índices marcam onde cada categoria começa e termina. Assim, cada thread descobre com duas leituras contra quem precisa se comparar. Além disso, threads vizinhas leem os mesmos dados ao mesmo tempo, o que a GPU atende de uma só vez (*broadcast*).
</details>

<details>
<summary><b>2. Características num vetor <code>float</code> achatado</b></summary>

<br>

Um único vetor com 5 valores por app permite uma alocação e uma cópia para a GPU. A precisão `float` é a nativa e rápida da T4, que tem pouca vazão em `double`.
</details>

<details>
<summary><b>3. Mesma função de cálculo para CPU e GPU</b> · <code>__host__ __device__</code></summary>

<br>

Garante que CPU e GPU fazem exatamente a mesma conta. Com isso, a comparação de desempenho é justa e a validação compara resultados, não implementações diferentes.
</details>

<details>
<summary><b>4. Medição com eventos CUDA</b> · aquecimento e média de repetições</summary>

<br>

Eventos `cudaEvent` separam o tempo em cópia de ida (H2D), cálculo (GPU) e cópia de volta (D2H). Uma execução de aquecimento roda antes, para que a inicialização da GPU não entre na conta. São reportados dois speedups: só do cálculo e total, com as cópias.
</details>

<details>
<summary><b>5. Validação automática contra a CPU</b></summary>

<br>

O `app_sequencial` salva a saturação de cada app em `referencia_cpu.txt`. O `app_paralelo` compara cada resultado da GPU usando **erro relativo** e aceita diferenças de até **0,0001**, já que CPU e GPU arredondam ponto flutuante de forma levemente diferente. Resultado: **erro máximo de 0,000000** nas duas versões.
</details>

<details>
<summary><b>6. Dados simulados reproduzíveis</b> · semente fixa <code>srand(42)</code></summary>

<br>

Sem o arquivo de dados, o programa gera dados simulados com os **nomes e tamanhos reais** das 33 categorias. O desbalanceamento real fica preservado, e os dois apps geram exatamente os mesmos dados.
</details>

---

## Consequências

**Positivo:**
* A versão balanceada ocupa a GPU de verdade: **8.949 threads ativas** contra 33, e um ganho de **164x** sobre a CPU.
* O experimento mostra, com números, que **a forma de dividir o trabalho importa mais que o hardware**.
* A validação automática garante que o ganho de velocidade não custou nenhuma precisão.
* A solução escala: com o multiplicador de dados (`mult`), o dataset cresce e a GPU continua ocupada.

**Negativo:**
* CUDA exige gerenciar a memória à mão (`cudaMalloc`, `cudaMemcpy`, `cudaFree`), o que é mais trabalhoso que o OpenMP do trabalho 1.
* A carga por thread ainda varia de 42 a 1.747 comparações. Um warp que cai na fronteira entre duas categorias sofre **divergência**, porque as threads executam laços de tamanhos diferentes. O impacto é pequeno: são no máximo 33 fronteiras para cerca de 280 warps.
* Para datasets pequenos, as cópias CPU ↔ GPU (~0,12 ms) custam quase o mesmo que o cálculo (0,19 ms).
* Depende de GPU NVIDIA, e por isso do Google Colab, para quem não tem placa própria.
* A função `rand()` gera números diferentes no Linux e no Windows. Os dois apps precisam rodar no mesmo ambiente para a validação bater.

### Melhorias futuras
* **Memória compartilhada (*tiling*)**, para reduzir leituras da memória global em datasets grandes.
* **Streams CUDA** com `cudaMemcpyAsync`, para sobrepor cópia e cálculo.
* **Simetria** `sat(i,j) = sat(j,i)`, para cortar o trabalho pela metade.

---

## Conformidade
* O repositório deverá ser público;
* A aplicação deverá ser devidamente documentada;
* Manter a etiqueta de *clean code*;
* Cada commit deverá seguir *conventional commits*;
* Caso seja criada mais uma branch, ela deverá ser nomeada também seguindo *conventional commits*;
* Todo resultado da GPU deverá ser **validado contra a versão sequencial** antes de ser reportado;
* Ao término, o código precisa estar testado e funcional.

---

## Notas
* **Autores:** Henrique Luan Fritz, Luan Vitor Casali Dallabrida e Lucas Pannebecker Sckenal
* **Versão:** 1.0
* **Changelog:**
  * **0.1:** Versão inicialmente proposta (GPU desbalanceada vs. balanceada)
  * **1.0:** Saída padronizada, validação automática e documentação final

---

## Estrutura do Projeto

```
PP_DatasetAppsGooglePlayStore
 ┣ /assets
 ┣ /docs
 ┣ app_sequencial.cu   → versão de referência (CPU, 1 núcleo)
 ┣ app_paralelo.cu     → GPU desbalanceada vs. GPU balanceada
 ┣ app_completo.ipynb  → notebook pronto para o Google Colab
 ┣ dataset.zip
 ┗ README.md
```

## Preparação dos Dados
O programa lê o arquivo pré-processado `dados_playstore.txt`, gerado a partir do `googleplaystore.csv`, com o formato:

```
N NUM_CATS
NOME_CATEGORIA inicio fim      ← uma linha por categoria
cat_id f0 f1 f2 f3 f4          ← uma linha por app
```

Se o arquivo não estiver na pasta, os dois programas usam automaticamente **dados simulados**, com os tamanhos reais das 33 categorias.

## Como Executar

### No Google Colab (recomendado)
1. Abra o `app_completo.ipynb` no Colab;
2. Ative a GPU em **Ambiente de execução → Alterar o tipo de ambiente → T4 GPU**;
3. Execute as células em ordem. **O sequencial precisa rodar antes do paralelo**, porque gera a referência usada no speedup e na validação.

### Pelo terminal (Linux com GPU NVIDIA)

```bash
# Compilar e executar a versão sequencial (gera referencia_cpu.txt)
nvcc -O3 -arch=sm_75 app_sequencial.cu -o app_sequencial
./app_sequencial

# Compilar e executar a versão paralela
nvcc -O3 -arch=sm_75 app_paralelo.cu -o app_paralelo
./app_paralelo
```

**Argumentos opcionais:**

```bash
./app_sequencial [arquivo|simulado] [multiplicador] [repeticoes]
./app_paralelo   [arquivo|simulado] [multiplicador] [threads_por_bloco] [repeticoes]

# Exemplo: dataset 4x maior, 512 threads por bloco, 10 repetições
./app_sequencial simulado 4 10
./app_paralelo   simulado 4 512 10
```

### Referências

L. Gupta, "Google Play Store Apps," Feb 2019. [Online]. Available: https://www.kaggle.com/lava18/google-play-store-apps

<div align="center">

---

<sub>Feito para a disciplina de Programação Paralela · CUDA C · Tesla T4</sub>

</div>
