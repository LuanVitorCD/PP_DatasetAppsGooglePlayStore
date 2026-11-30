
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>
#include <chrono>

#define ARQUIVO_PADRAO "dados_playstore.txt"
#define ARQUIVO_REF_CPU "referencia_cpu.txt"
#define REPETICOES_PADRAO 5
#define MULT_PADRAO 1
#define THREADS_PADRAO 256

#define MAX_CATS 64
#define NUM_FEATURES 5
#define SIGMA 0.25f

// Macro auxiliar para checar erros da API CUDA (padrao do Passo 3)
#define CHECAR_CUDA(chamada)                                                      \
    do {                                                                          \
        cudaError_t err = (chamada);                                              \
        if (err != cudaSuccess) {                                                 \
            fprintf(stderr, "Erro CUDA em %s:%d -> %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err));                                     \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

// Nomes reais das 33 categorias do googleplaystore.csv (em ordem decrescente de tamanho)
const char *NOMES_PADRAO[33] = {
    "FAMILY", "GAME", "TOOLS", "PRODUCTIVITY", "MEDICAL",
    "COMMUNICATION", "FINANCE", "SPORTS", "PHOTOGRAPHY", "LIFESTYLE",
    "PERSONALIZATION", "BUSINESS", "HEALTH_AND_FITNESS", "SOCIAL", "SHOPPING",
    "NEWS_AND_MAGAZINES", "TRAVEL_AND_LOCAL", "DATING", "BOOKS_AND_REFERENCE", "VIDEO_PLAYERS",
    "EDUCATION", "ENTERTAINMENT", "MAPS_AND_NAVIGATION", "FOOD_AND_DRINK", "HOUSE_AND_HOME",
    "WEATHER", "AUTO_AND_VEHICLES", "LIBRARIES_AND_DEMO", "ART_AND_DESIGN", "COMICS",
    "PARENTING", "EVENTS", "BEAUTY"
};

// Quantidade de apps por categoria no googleplaystore.csv (soma = 8949)
const int QTD_PADRAO[33] = {
    1747, 1097, 734, 351, 350, 328, 323, 319, 314, 303, 297,
    284,  259,  233, 226, 178, 172, 159, 149, 147, 118, 109,
    100,  89,   82,  76,  75,  73,  62,  58,  50,  45,  42
};

// Dados globais na CPU (Host)
int total_apps = 0;
int num_cats = 0;
float *h_features = NULL;
int *h_app_cat = NULL;
int h_cat_inicio[MAX_CATS];
int h_cat_fim[MAX_CATS];
char nomes_cats[MAX_CATS][40];

// Estatisticas por categoria
double sat_media[MAX_CATS];
double sat_maior[MAX_CATS];
double sat_menor[MAX_CATS];

// =============================================================================
// FORMATACAO DA SAIDA (mesmas funcoes do app_sequencial)
// =============================================================================
#define LARGURA 88

// Anel de buffers: permite varias chamadas de num() no mesmo printf
static char *buffer_anel(void)
{
    static char buffers[32][64];
    static int prox = 0;
    char *b = buffers[prox];
    prox = (prox + 1) % 32;
    return b;
}

// Numero no padrao brasileiro (1.234.567,89), nunca em notacao cientifica
const char *num(double v, int casas)
{
    char tmp[64];
    char *out = buffer_anel();
    snprintf(tmp, sizeof(tmp), "%.*f", casas, fabs(v));

    char *ponto = strchr(tmp, '.');
    int len_int = ponto ? (int)(ponto - tmp) : (int)strlen(tmp);

    int o = 0;
    if (v < 0) out[o++] = '-';
    for (int i = 0; i < len_int; i++) {
        if (i > 0 && (len_int - i) % 3 == 0) out[o++] = '.';
        out[o++] = tmp[i];
    }
    if (ponto) {
        out[o++] = ',';
        strcpy(out + o, ponto + 1);
    } else {
        out[o] = '\0';
    }
    return out;
}

// Speedup com sufixo "x"; abaixo de 1 indica quantas vezes ficou mais lento
const char *speedup(double s)
{
    char *out = buffer_anel();
    if (s >= 1.0)
        snprintf(out, 64, "%sx mais rapido", num(s, 2));
    else
        snprintf(out, 64, "%sx mais LENTO", num(1.0 / s, 2));
    return out;
}

void linha(char c)
{
    for (int i = 0; i < LARGURA; i++) putchar(c);
    putchar('\n');
}

void cabecalho(const char *subtitulo)
{
    linha('=');
    printf("  ANALISE DE DADOS - GOOGLE PLAY STORE\n");
    printf("  %s\n", subtitulo);
    linha('=');
}

void secao(int n, const char *fmt, ...)
{
    printf("\n[%d] ", n);
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    putchar('\n');
    linha('-');
}

// Linha "Rotulo ........ valor" com os valores alinhados (recuo configuravel)
void vcampo(int recuo, const char *rotulo, const char *fmt, va_list ap)
{
    int len = (int)strlen(rotulo);
    printf("%*s%s ", recuo, "", rotulo);
    for (int i = len + recuo; i < 30; i++) putchar('.');
    putchar(' ');
    vprintf(fmt, ap);
    putchar('\n');
}

void campo(const char *rotulo, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vcampo(2, rotulo, fmt, ap);
    va_end(ap);
}

void subcampo(const char *rotulo, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vcampo(6, rotulo, fmt, ap);
    va_end(ap);
}

// -----------------------------------------------------------------------------
// Funcao compartilhada CPU/GPU (__host__ __device__, padrao do Ray Tracer)
// -----------------------------------------------------------------------------
__host__ __device__ float calcular_saturacao_app(int i, int inicio, int fim,
                                                 const float *features)
{
    const int base_i = i * NUM_FEATURES;
    const float f0 = features[base_i + 0];
    const float f1 = features[base_i + 1];
    const float f2 = features[base_i + 2];
    const float f3 = features[base_i + 3];
    const float f4 = features[base_i + 4];

    const float inv_2sigma2 = 1.0f / (2.0f * SIGMA * SIGMA);
    float soma = 0.0f;

    for (int j = inicio; j < fim; j++) {
        const int base_j = j * NUM_FEATURES;
        const float d0 = f0 - features[base_j + 0];
        const float d1 = f1 - features[base_j + 1];
        const float d2 = f2 - features[base_j + 2];
        const float d3 = f3 - features[base_j + 3];
        const float d4 = f4 - features[base_j + 4];

        const float dist2 = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4;
        soma += expf(-dist2 * inv_2sigma2);
    }

    return soma;
}

// -----------------------------------------------------------------------------
// GPU DESBALANCEADA: 1 thread por categoria (gera forte Load Imbalance)
// -----------------------------------------------------------------------------
__global__ void gpu_desbalanceado(const float *features, const int *cat_inicio,
                                  const int *cat_fim, float *saturacao,
                                  int num_cats)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= num_cats) return;

    int inicio = cat_inicio[c];
    int fim = cat_fim[c];
    for (int i = inicio; i < fim; i++) {
        saturacao[i] = calcular_saturacao_app(i, inicio, fim, features);
    }
}

// -----------------------------------------------------------------------------
// GPU BALANCEADA: 1 thread por aplicativo (ordenado por categoria)
// -----------------------------------------------------------------------------
__global__ void gpu_balanceado(const float *features, const int *app_cat,
                               const int *cat_inicio, const int *cat_fim,
                               float *saturacao, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int c = app_cat[i];
    int inicio = cat_inicio[c];
    int fim = cat_fim[c];
    saturacao[i] = calcular_saturacao_app(i, inicio, fim, features);
}

// Fallback interno caso referencia_cpu.txt ainda nao tenha sido gerado
void executar_cpu_fallback(float *sat_cpu)
{
    for (int c = 0; c < num_cats; c++) {
        int inicio = h_cat_inicio[c];
        int fim = h_cat_fim[c];
        for (int i = inicio; i < fim; i++) {
            sat_cpu[i] = calcular_saturacao_app(i, inicio, fim, h_features);
        }
    }
}

// Carrega o arquivo pre-processado (mesmo formato do app_sequencial)
int ler_arquivo(const char *caminho, int mult)
{
    FILE *fp = fopen(caminho, "r");
    if (fp == NULL)
        return 0;

    int n_base = 0;
    if (fscanf(fp, "%d %d", &n_base, &num_cats) != 2 || num_cats > MAX_CATS) {
        fclose(fp);
        return 0;
    }

    int base_ini[MAX_CATS], base_fim[MAX_CATS];
    for (int c = 0; c < num_cats; c++) {
        if (fscanf(fp, "%39s %d %d", nomes_cats[c], &base_ini[c], &base_fim[c]) != 3) {
            fclose(fp);
            return 0;
        }
    }

    float *base_feat = (float *)malloc((size_t)n_base * NUM_FEATURES * sizeof(float));
    int *base_cat = (int *)malloc((size_t)n_base * sizeof(int));
    if (base_feat == NULL || base_cat == NULL) {
        free(base_feat);
        free(base_cat);
        fclose(fp);
        return 0;
    }

    for (int i = 0; i < n_base; i++) {
        if (fscanf(fp, "%d %f %f %f %f %f",
                   &base_cat[i],
                   &base_feat[i * NUM_FEATURES + 0],
                   &base_feat[i * NUM_FEATURES + 1],
                   &base_feat[i * NUM_FEATURES + 2],
                   &base_feat[i * NUM_FEATURES + 3],
                   &base_feat[i * NUM_FEATURES + 4]) != 6) {
            free(base_feat);
            free(base_cat);
            fclose(fp);
            return 0;
        }
    }
    fclose(fp);

    total_apps = n_base * mult;
    h_features = (float *)malloc((size_t)total_apps * NUM_FEATURES * sizeof(float));
    h_app_cat = (int *)malloc((size_t)total_apps * sizeof(int));

    int pos = 0;
    for (int c = 0; c < num_cats; c++) {
        h_cat_inicio[c] = pos;
        for (int m = 0; m < mult; m++) {
            for (int i = base_ini[c]; i < base_fim[c]; i++) {
                h_app_cat[pos] = c;
                for (int k = 0; k < NUM_FEATURES; k++) {
                    h_features[pos * NUM_FEATURES + k] = base_feat[i * NUM_FEATURES + k];
                }
                pos++;
            }
        }
        h_cat_fim[c] = pos;
    }

    free(base_feat);
    free(base_cat);
    return 1;
}

// Gera os mesmos dados simulados do app_sequencial (mesma semente 42)
void gerar_dados_simulados(int mult)
{
    num_cats = 33;
    total_apps = 0;
    for (int c = 0; c < num_cats; c++) {
        total_apps += QTD_PADRAO[c] * mult;
        strncpy(nomes_cats[c], NOMES_PADRAO[c], 39);
        nomes_cats[c][39] = '\0';
    }

    h_features = (float *)malloc((size_t)total_apps * NUM_FEATURES * sizeof(float));
    h_app_cat = (int *)malloc((size_t)total_apps * sizeof(int));

    srand(42);
    int pos = 0;
    for (int c = 0; c < num_cats; c++) {
        h_cat_inicio[c] = pos;
        int qtd = QTD_PADRAO[c] * mult;
        for (int i = 0; i < qtd; i++) {
            h_app_cat[pos] = c;
            for (int k = 0; k < NUM_FEATURES; k++) {
                h_features[pos * NUM_FEATURES + k] = (float)rand() / (float)RAND_MAX;
            }
            pos++;
        }
        h_cat_fim[c] = pos;
    }
}

// Tenta carregar a referencia gerada pelo app_sequencial
int carregar_referencia_cpu(float *sat_cpu, double *ms_cpu_out)
{
    FILE *fp = fopen(ARQUIVO_REF_CPU, "r");
    if (fp == NULL) return 0;

    int n_ref = 0;
    double ms_ref = 0.0;
    if (fscanf(fp, "%d %lf", &n_ref, &ms_ref) != 2 || n_ref != total_apps) {
        fclose(fp);
        return 0;
    }

    for (int i = 0; i < total_apps; i++) {
        if (fscanf(fp, "%f", &sat_cpu[i]) != 1) {
            fclose(fp);
            return 0;
        }
    }
    fclose(fp);
    *ms_cpu_out = ms_ref;
    return 1;
}

// Valida os resultados da GPU contra a referencia da CPU
float validar_resultado(const float *ref_cpu, const float *res_gpu, int n,
                        int *erros_out)
{
    float max_erro_rel = 0.0f;
    int erros = 0;
    for (int i = 0; i < n; i++) {
        float diff = fabsf(ref_cpu[i] - res_gpu[i]);
        float denom = fmaxf(1.0f, fabsf(ref_cpu[i]));
        float erro_rel = diff / denom;
        if (erro_rel > max_erro_rel) max_erro_rel = erro_rel;
        if (erro_rel > 0.0001f) erros++;
    }
    *erros_out = erros;
    return max_erro_rel;
}

// Consolida estatisticas por categoria a partir do resultado da GPU balanceada
void consolidar_estatisticas(const float *sat)
{
    for (int c = 0; c < num_cats; c++) {
        int inicio = h_cat_inicio[c];
        int fim = h_cat_fim[c];
        int qtd = fim - inicio;

        double soma = 0.0;
        double mx = sat[inicio];
        double mn = sat[inicio];

        for (int i = inicio; i < fim; i++) {
            double s = sat[i];
            soma += s;
            if (s > mx) mx = s;
            if (s < mn) mn = s;
        }

        sat_media[c] = soma / qtd;
        sat_maior[c] = mx;
        sat_menor[c] = mn;
    }
}

int main(int argc, char *argv[])
{
    const char *arquivo = (argc > 1) ? argv[1] : ARQUIVO_PADRAO;
    int mult = (argc > 2) ? atoi(argv[2]) : MULT_PADRAO;
    int threads_bloco = (argc > 3) ? atoi(argv[3]) : THREADS_PADRAO;
    int repeticoes = (argc > 4) ? atoi(argv[4]) : REPETICOES_PADRAO;

    if (mult < 1) mult = 1;
    if (threads_bloco < 32 || threads_bloco > 1024) threads_bloco = THREADS_PADRAO;
    if (repeticoes < 1) repeticoes = 1;

    int usou_arquivo = 0;
    if (strcmp(arquivo, "simulado") != 0) {
        usou_arquivo = ler_arquivo(arquivo, mult);
    }

    char nome_exibicao[128];
    if (usou_arquivo) {
        snprintf(nome_exibicao, sizeof(nome_exibicao), "%s (mult %dx)", arquivo, mult);
    } else {
        gerar_dados_simulados(mult);
        snprintf(nome_exibicao, sizeof(nome_exibicao), "googleplaystore.csv [simulado, mult %dx]", mult);
    }

    size_t bytes_feat = (size_t)total_apps * NUM_FEATURES * sizeof(float);
    size_t bytes_app_cat = (size_t)total_apps * sizeof(int);
    size_t bytes_cats = (size_t)num_cats * sizeof(int);
    size_t bytes_out = (size_t)total_apps * sizeof(float);

    float *h_sat_cpu = (float *)malloc(bytes_out);
    float *h_sat_desb = (float *)malloc(bytes_out);
    float *h_sat_bal = (float *)malloc(bytes_out);

    // Carrega tempo e referencia do app_sequencial (ou calcula na hora se nao existir)
    double ms_cpu = 0.0;
    int carregou_ref = carregar_referencia_cpu(h_sat_cpu, &ms_cpu);
    if (!carregou_ref) {
        double soma_cpu = 0.0;
        for (int r = 0; r < repeticoes; r++) {
            auto t0 = std::chrono::high_resolution_clock::now();
            executar_cpu_fallback(h_sat_cpu);
            auto t1 = std::chrono::high_resolution_clock::now();
            soma_cpu += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        ms_cpu = soma_cpu / repeticoes;
    }

    // =========================================================================
    // ALOCACAO NA GPU E EVENTOS DE MEDICAO
    // =========================================================================
    float *d_features, *d_sat;
    int *d_app_cat, *d_cat_inicio, *d_cat_fim;

    CHECAR_CUDA(cudaMalloc(&d_features, bytes_feat));
    CHECAR_CUDA(cudaMalloc(&d_app_cat, bytes_app_cat));
    CHECAR_CUDA(cudaMalloc(&d_cat_inicio, bytes_cats));
    CHECAR_CUDA(cudaMalloc(&d_cat_fim, bytes_cats));
    CHECAR_CUDA(cudaMalloc(&d_sat, bytes_out));

    cudaEvent_t ev_ini, ev_pos_h2d, ev_pos_gpu, ev_fim;
    CHECAR_CUDA(cudaEventCreate(&ev_ini));
    CHECAR_CUDA(cudaEventCreate(&ev_pos_h2d));
    CHECAR_CUDA(cudaEventCreate(&ev_pos_gpu));
    CHECAR_CUDA(cudaEventCreate(&ev_fim));

    int blocos_desb = (num_cats + threads_bloco - 1) / threads_bloco;
    int blocos_bal = (total_apps + threads_bloco - 1) / threads_bloco;

    // Aquecimento da GPU
    CHECAR_CUDA(cudaMemcpy(d_features, h_features, bytes_feat, cudaMemcpyHostToDevice));
    CHECAR_CUDA(cudaMemcpy(d_app_cat, h_app_cat, bytes_app_cat, cudaMemcpyHostToDevice));
    CHECAR_CUDA(cudaMemcpy(d_cat_inicio, h_cat_inicio, bytes_cats, cudaMemcpyHostToDevice));
    CHECAR_CUDA(cudaMemcpy(d_cat_fim, h_cat_fim, bytes_cats, cudaMemcpyHostToDevice));
    gpu_balanceado<<<blocos_bal, threads_bloco>>>(d_features, d_app_cat, d_cat_inicio, d_cat_fim, d_sat, total_apps);
    CHECAR_CUDA(cudaDeviceSynchronize());

    // =========================================================================
    // 1. EXECUCAO GPU DESBALANCEADA (1 thread por categoria)
    // =========================================================================
    double desb_h2d = 0.0, desb_gpu = 0.0, desb_d2h = 0.0;
    for (int r = 0; r < repeticoes; r++) {
        CHECAR_CUDA(cudaEventRecord(ev_ini));
        CHECAR_CUDA(cudaMemcpy(d_features, h_features, bytes_feat, cudaMemcpyHostToDevice));
        CHECAR_CUDA(cudaMemcpy(d_cat_inicio, h_cat_inicio, bytes_cats, cudaMemcpyHostToDevice));
        CHECAR_CUDA(cudaMemcpy(d_cat_fim, h_cat_fim, bytes_cats, cudaMemcpyHostToDevice));
        CHECAR_CUDA(cudaEventRecord(ev_pos_h2d));

        gpu_desbalanceado<<<blocos_desb, threads_bloco>>>(d_features, d_cat_inicio, d_cat_fim, d_sat, num_cats);
        CHECAR_CUDA(cudaGetLastError());
        CHECAR_CUDA(cudaEventRecord(ev_pos_gpu));

        CHECAR_CUDA(cudaMemcpy(h_sat_desb, d_sat, bytes_out, cudaMemcpyDeviceToHost));
        CHECAR_CUDA(cudaEventRecord(ev_fim));
        CHECAR_CUDA(cudaEventSynchronize(ev_fim));

        float t1, t2, t3;
        CHECAR_CUDA(cudaEventElapsedTime(&t1, ev_ini, ev_pos_h2d));
        CHECAR_CUDA(cudaEventElapsedTime(&t2, ev_pos_h2d, ev_pos_gpu));
        CHECAR_CUDA(cudaEventElapsedTime(&t3, ev_pos_gpu, ev_fim));
        desb_h2d += t1; desb_gpu += t2; desb_d2h += t3;
    }
    desb_h2d /= repeticoes;
    desb_gpu /= repeticoes;
    desb_d2h /= repeticoes;
    double desb_total = desb_h2d + desb_gpu + desb_d2h;

    // =========================================================================
    // 2. EXECUCAO GPU BALANCEADA (1 thread por aplicativo)
    // =========================================================================
    double bal_h2d = 0.0, bal_gpu = 0.0, bal_d2h = 0.0;
    for (int r = 0; r < repeticoes; r++) {
        CHECAR_CUDA(cudaEventRecord(ev_ini));
        CHECAR_CUDA(cudaMemcpy(d_features, h_features, bytes_feat, cudaMemcpyHostToDevice));
        CHECAR_CUDA(cudaMemcpy(d_app_cat, h_app_cat, bytes_app_cat, cudaMemcpyHostToDevice));
        CHECAR_CUDA(cudaMemcpy(d_cat_inicio, h_cat_inicio, bytes_cats, cudaMemcpyHostToDevice));
        CHECAR_CUDA(cudaMemcpy(d_cat_fim, h_cat_fim, bytes_cats, cudaMemcpyHostToDevice));
        CHECAR_CUDA(cudaEventRecord(ev_pos_h2d));

        gpu_balanceado<<<blocos_bal, threads_bloco>>>(d_features, d_app_cat, d_cat_inicio, d_cat_fim, d_sat, total_apps);
        CHECAR_CUDA(cudaGetLastError());
        CHECAR_CUDA(cudaEventRecord(ev_pos_gpu));

        CHECAR_CUDA(cudaMemcpy(h_sat_bal, d_sat, bytes_out, cudaMemcpyDeviceToHost));
        CHECAR_CUDA(cudaEventRecord(ev_fim));
        CHECAR_CUDA(cudaEventSynchronize(ev_fim));

        float t1, t2, t3;
        CHECAR_CUDA(cudaEventElapsedTime(&t1, ev_ini, ev_pos_h2d));
        CHECAR_CUDA(cudaEventElapsedTime(&t2, ev_pos_h2d, ev_pos_gpu));
        CHECAR_CUDA(cudaEventElapsedTime(&t3, ev_pos_gpu, ev_fim));
        bal_h2d += t1; bal_gpu += t2; bal_d2h += t3;
    }
    bal_h2d /= repeticoes;
    bal_gpu /= repeticoes;
    bal_d2h /= repeticoes;
    double bal_total = bal_h2d + bal_gpu + bal_d2h;

    // Validacao e estatisticas
    int erros_desb = 0, erros_bal = 0;
    float max_err_desb = validar_resultado(h_sat_cpu, h_sat_desb, total_apps, &erros_desb);
    float max_err_bal = validar_resultado(h_sat_cpu, h_sat_bal, total_apps, &erros_bal);
    consolidar_estatisticas(h_sat_bal);

    // Maior e menor categoria
    long long total_pares = 0;
    int idx_maior = 0, idx_menor = 0;
    long long pares_maior = -1, pares_menor = -1;
    for (int c = 0; c < num_cats; c++) {
        long long qtd = h_cat_fim[c] - h_cat_inicio[c];
        long long pares = qtd * qtd;
        total_pares += pares;
        if (pares_maior < 0 || pares > pares_maior) {
            pares_maior = pares;
            idx_maior = c;
        }
        if (pares_menor < 0 || pares < pares_menor) {
            pares_menor = pares;
            idx_menor = c;
        }
    }

    int apps_maior = h_cat_fim[idx_maior] - h_cat_inicio[idx_maior];
    int apps_menor = h_cat_fim[idx_menor] - h_cat_inicio[idx_menor];

    int lancadas_desb = blocos_desb * threads_bloco;
    int lancadas_bal = blocos_bal * threads_bloco;
    int ociosas_desb = lancadas_desb - num_cats;
    int ociosas_bal = lancadas_bal - total_apps;

    // =========================================================================
    // RESULTADOS
    // =========================================================================
    cabecalho("MAPA DE SATURACAO (BLUE OCEAN)  |  VERSAO PARALELA (GPU / CUDA)");

    secao(1, "CONFIGURACAO DA EXECUCAO");
    campo("Arquivo", "%s", nome_exibicao);
    campo("Apps analisados", "%s", num(total_apps, 0));
    campo("Categorias", "%d", num_cats);
    campo("Comparacoes (pares)", "%s  (soma de N^2 de cada categoria)", num((double)total_pares, 0));
    campo("Threads por bloco", "%d", threads_bloco);
    campo("Repeticoes", "%d", repeticoes);
    campo("Referencia da CPU", "%s",
          carregou_ref ? "referencia_cpu.txt (gerada pelo app_sequencial)"
                       : "calculada agora (referencia_cpu.txt nao encontrado)");

    secao(2, "CARGA: MAIOR x MENOR CATEGORIA");
    printf("  %-6s %-20s %8s %14s %9s\n", "", "Categoria", "Apps", "Pares", "% Carga");
    printf("  %-6s %-20s %8s %14s %8s%%\n", "Maior", nomes_cats[idx_maior],
           num(apps_maior, 0), num((double)pares_maior, 0),
           num(100.0 * pares_maior / total_pares, 2));
    printf("  %-6s %-20s %8s %14s %8s%%\n", "Menor", nomes_cats[idx_menor],
           num(apps_menor, 0), num((double)pares_menor, 0),
           num(100.0 * pares_menor / total_pares, 2));
    printf("\n  -> A maior categoria exige %sx mais comparacoes que a menor.\n",
           num((double)pares_maior / pares_menor, 2));

    secao(3, "DIVISAO DE CARGA ENTRE AS THREADS");
    printf("  [DESB] GPU Desbalanceada\n");
    subcampo("Metodo de separacao", "Por categoria (1 thread processa uma categoria inteira)");
    subcampo("Grade", "%s bloco(s) x %d threads = %s threads",
             num(blocos_desb, 0), threads_bloco, num(lancadas_desb, 0));
    subcampo("Threads ativas", "%s (1 por categoria)", num(num_cats, 0));
    subcampo("Threads ociosas", "%s (%s%% da grade)",
             num(ociosas_desb, 0), num(100.0 * ociosas_desb / lancadas_desb, 1));
    subcampo("Dados por thread", "de %s a %s apps (%s a %s pares)",
             num(apps_menor, 0), num(apps_maior, 0),
             num((double)pares_menor, 0), num((double)pares_maior, 0));
    subcampo("Thread mais carregada", "faz %s%% de todo o trabalho sozinha (%s)",
             num(100.0 * pares_maior / total_pares, 2), nomes_cats[idx_maior]);

    printf("\n  [BAL] GPU Balanceada\n");
    subcampo("Metodo de separacao", "Por aplicativo (1 thread por app, apps ordenados por categoria)");
    subcampo("Grade", "%s bloco(s) x %d threads = %s threads",
             num(blocos_bal, 0), threads_bloco, num(lancadas_bal, 0));
    subcampo("Threads ativas", "%s (1 por app)", num(total_apps, 0));
    subcampo("Threads ociosas", "%s (%s%% da grade, so no ultimo bloco)",
             num(ociosas_bal, 0), num(100.0 * ociosas_bal / lancadas_bal, 1));
    subcampo("Dados por thread", "1 app (de %s a %s pares, conforme a categoria)",
             num(apps_menor, 0), num(apps_maior, 0));
    subcampo("Thread mais carregada", "faz %s%% de todo o trabalho",
             num(100.0 * apps_maior / total_pares, 4));

    secao(4, "DESEMPENHO (MEDIA DE %d REPETICOES)", repeticoes);
    printf("  %-20s %10s %10s %10s %12s %10s\n",
           "Versao", "H2D (ms)", "GPU (ms)", "D2H (ms)", "Total (ms)", "Speedup");
    linha('-');
    printf("  %-20s %10s %10s %10s %12s %9sx\n",
           "CPU Sequencial (SEQ)", "-", "-", "-", num(ms_cpu, 3), num(1.0, 2));
    printf("  %-20s %10s %10s %10s %12s %9sx\n",
           "GPU Desbal. (DESB)", num(desb_h2d, 3), num(desb_gpu, 3), num(desb_d2h, 3),
           num(desb_total, 3), num(ms_cpu / desb_total, 2));
    printf("  %-20s %10s %10s %10s %12s %9sx\n",
           "GPU Balanc. (BAL)", num(bal_h2d, 3), num(bal_gpu, 3), num(bal_d2h, 3),
           num(bal_total, 3), num(ms_cpu / bal_total, 2));
    linha('-');
    printf("  Legenda: H2D = copia CPU->GPU | GPU = tempo de calculo | D2H = copia GPU->CPU\n");
    printf("           Speedup = tempo da CPU / tempo total da versao (> 1 = mais rapido)\n");

    secao(5, "GANHOS E VALIDACAO");
    campo("DESB vs CPU (so calculo)", "%s", speedup(ms_cpu / desb_gpu));
    campo("BAL vs CPU (so calculo)", "%s", speedup(ms_cpu / bal_gpu));
    campo("BAL vs DESB (so calculo)", "%s", speedup(desb_gpu / bal_gpu));
    campo("BAL vs DESB (total)", "%s", speedup(desb_total / bal_total));
    printf("\n");
    campo("Validacao DESB", "%s  (%s divergencias | erro rel. max: %s)",
          erros_desb == 0 ? "CORRETO" : "DIVERGENTE", num(erros_desb, 0), num(max_err_desb, 6));
    campo("Validacao BAL", "%s  (%s divergencias | erro rel. max: %s)",
          erros_bal == 0 ? "CORRETO" : "DIVERGENTE", num(erros_bal, 0), num(max_err_bal, 6));
    linha('=');

    // Liberacao de memoria
    cudaEventDestroy(ev_ini);
    cudaEventDestroy(ev_pos_h2d);
    cudaEventDestroy(ev_pos_gpu);
    cudaEventDestroy(ev_fim);
    cudaFree(d_features);
    cudaFree(d_app_cat);
    cudaFree(d_cat_inicio);
    cudaFree(d_cat_fim);
    cudaFree(d_sat);
    free(h_sat_cpu);
    free(h_sat_desb);
    free(h_sat_bal);
    free(h_features);
    free(h_app_cat);

    return 0;
}
