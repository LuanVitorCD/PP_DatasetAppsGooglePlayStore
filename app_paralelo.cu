#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

// Macro auxiliar para checar erros da API CUDA
#define CHECAR_CUDA(chamada)                                                      \
    do {                                                                          \
        cudaError_t err = (chamada);                                              \
        if (err != cudaSuccess) {                                                 \
            fprintf(stderr, "Erro CUDA em %s:%d -> %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err));                                     \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

// Nomes reais das 33 categorias do googleplaystore.csv (em ordem decrescente)
const char *NOMES_PADRAO[33] = {
    "FAMILY", "GAME", "TOOLS", "PRODUCTIVITY", "MEDICAL",
    "COMMUNICATION", "FINANCE", "SPORTS", "PHOTOGRAPHY", "LIFESTYLE",
    "PERSONALIZATION", "BUSINESS", "HEALTH_AND_FITNESS", "SOCIAL", "SHOPPING",
    "NEWS_AND_MAGAZINES", "TRAVEL_AND_LOCAL", "DATING", "BOOKS_AND_REFERENCE", "VIDEO_PLAYERS",
    "EDUCATION", "ENTERTAINMENT", "MAPS_AND_NAVIGATION", "FOOD_AND_DRINK", "HOUSE_AND_HOME",
    "WEATHER", "AUTO_AND_VEHICLES", "LIBRARIES_AND_DEMO", "ART_AND_DESIGN", "COMICS",
    "PARENTING", "EVENTS", "BEAUTY"
};

// Quantidade de apps por categoria no dataset original (soma = 8949)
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

// Funcao compartilhada CPU/GPU: calcula a saturacao (KDE Gaussiano) de um app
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

// Kernel CUDA balanceado: 1 thread por aplicativo (apps contiguos por categoria)
__global__ void gpu_balanceado(const float *features, const int *app_cat,
                               const int *cat_inicio, const int *cat_fim,
                               float *saturacao, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    int c = app_cat[i];
    int inicio = cat_inicio[c];
    int fim = cat_fim[c];

    saturacao[i] = calcular_saturacao_app(i, inicio, fim, features);
}

// Fallback na CPU caso referencia_cpu.txt nao exista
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

// Le o arquivo pre-processado (mesmo formato do app_sequencial)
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

// Gera os mesmos dados simulados do app_sequencial (semente 42)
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

// Carrega a referencia gerada pelo app_sequencial
int carregar_referencia_cpu(float *sat_cpu, double *ms_cpu_out)
{
    FILE *fp = fopen(ARQUIVO_REF_CPU, "r");
    if (fp == NULL)
        return 0;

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
float validar_resultado(const float *ref_cpu, const float *res_gpu, int n, int *erros_out)
{
    float max_erro_rel = 0.0f;
    int erros = 0;

    for (int i = 0; i < n; i++) {
        float diff = fabsf(ref_cpu[i] - res_gpu[i]);
        float denom = fmaxf(1.0f, fabsf(ref_cpu[i]));
        float erro_rel = diff / denom;

        if (erro_rel > max_erro_rel)
            max_erro_rel = erro_rel;
        if (erro_rel > 0.0001f)
            erros++;
    }

    *erros_out = erros;
    return max_erro_rel;
}

// Consolida media, maior e menor saturacao por categoria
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
    float *h_sat_gpu = (float *)malloc(bytes_out);

    // Carrega referencia da CPU (ou calcula agora se nao existir)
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

    // Alocacao na GPU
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

    int blocos = (total_apps + threads_bloco - 1) / threads_bloco;

    // Aquecimento da GPU
    CHECAR_CUDA(cudaMemcpy(d_features, h_features, bytes_feat, cudaMemcpyHostToDevice));
    CHECAR_CUDA(cudaMemcpy(d_app_cat, h_app_cat, bytes_app_cat, cudaMemcpyHostToDevice));
    CHECAR_CUDA(cudaMemcpy(d_cat_inicio, h_cat_inicio, bytes_cats, cudaMemcpyHostToDevice));
    CHECAR_CUDA(cudaMemcpy(d_cat_fim, h_cat_fim, bytes_cats, cudaMemcpyHostToDevice));
    gpu_balanceado<<<blocos, threads_bloco>>>(d_features, d_app_cat, d_cat_inicio, d_cat_fim, d_sat, total_apps);
    CHECAR_CUDA(cudaDeviceSynchronize());

    // Medindo o tempo na GPU (copia H2D + calculo + copia D2H)
    double ms_h2d = 0.0, ms_gpu = 0.0, ms_d2h = 0.0;
    for (int r = 0; r < repeticoes; r++) {
        CHECAR_CUDA(cudaEventRecord(ev_ini));
        CHECAR_CUDA(cudaMemcpy(d_features, h_features, bytes_feat, cudaMemcpyHostToDevice));
        CHECAR_CUDA(cudaMemcpy(d_app_cat, h_app_cat, bytes_app_cat, cudaMemcpyHostToDevice));
        CHECAR_CUDA(cudaMemcpy(d_cat_inicio, h_cat_inicio, bytes_cats, cudaMemcpyHostToDevice));
        CHECAR_CUDA(cudaMemcpy(d_cat_fim, h_cat_fim, bytes_cats, cudaMemcpyHostToDevice));
        CHECAR_CUDA(cudaEventRecord(ev_pos_h2d));

        gpu_balanceado<<<blocos, threads_bloco>>>(d_features, d_app_cat, d_cat_inicio, d_cat_fim, d_sat, total_apps);
        CHECAR_CUDA(cudaGetLastError());
        CHECAR_CUDA(cudaEventRecord(ev_pos_gpu));

        CHECAR_CUDA(cudaMemcpy(h_sat_gpu, d_sat, bytes_out, cudaMemcpyDeviceToHost));
        CHECAR_CUDA(cudaEventRecord(ev_fim));
        CHECAR_CUDA(cudaEventSynchronize(ev_fim));

        float t1, t2, t3;
        CHECAR_CUDA(cudaEventElapsedTime(&t1, ev_ini, ev_pos_h2d));
        CHECAR_CUDA(cudaEventElapsedTime(&t2, ev_pos_h2d, ev_pos_gpu));
        CHECAR_CUDA(cudaEventElapsedTime(&t3, ev_pos_gpu, ev_fim));
        ms_h2d += t1;
        ms_gpu += t2;
        ms_d2h += t3;
    }

    ms_h2d /= repeticoes;
    ms_gpu /= repeticoes;
    ms_d2h /= repeticoes;
    double ms_total = ms_h2d + ms_gpu + ms_d2h;

    // Validacao e estatisticas
    int erros = 0;
    float max_erro = validar_resultado(h_sat_cpu, h_sat_gpu, total_apps, &erros);
    consolidar_estatisticas(h_sat_gpu);

    // Metricas de carga
    long long total_pares = 0;
    int apps_maior = 0;
    for (int c = 0; c < num_cats; c++) {
        int qtd = h_cat_fim[c] - h_cat_inicio[c];
        total_pares += (long long)qtd * qtd;
        if (qtd > apps_maior)
            apps_maior = qtd;
    }

    int threads_lancadas = blocos * threads_bloco;
    int threads_ociosas = threads_lancadas - total_apps;

    // =====================================================
    // RESULTADOS
    // =====================================================
    printf("================================================================================\n");
    printf("                  ANALISE DE DADOS - GOOGLE PLAY STORE\n");
    printf("                PROCESSAMENTO PARALELO (GPU - BALANCEADO)\n");
    printf("================================================================================\n");

    printf("Arquivo: %s\n", nome_exibicao);
    printf("Apps analisados: %d\n", total_apps);
    printf("Categorias: %d\n", num_cats);
    printf("Comparacoes (pares): %lld\n", total_pares);
    printf("Repeticoes: %d\n", repeticoes);

    printf("\nSATURACAO POR CATEGORIA:\n");
    printf("--------------------------------------------------------------------------------\n");
    printf("%-20s %8s %12s %10s %10s %10s\n",
           "Categoria", "Apps", "Pares", "Media", "Maior", "Menor");
    printf("--------------------------------------------------------------------------------\n");

    for (int c = 0; c < num_cats; c++) {
        long long qtd = h_cat_fim[c] - h_cat_inicio[c];
        long long pares = qtd * qtd;
        printf("%-20s %8lld %12lld %10.2f %10.2f %10.2f\n",
               nomes_cats[c], qtd, pares, sat_media[c], sat_maior[c], sat_menor[c]);
    }
    printf("--------------------------------------------------------------------------------\n");

    printf("\nDIVISAO DO TRABALHO (1 THREAD POR APP):\n");
    printf("--------------------------------------------------------------------------------\n");
    printf("Grade GPU: %d blocos x %d threads = %d threads lancadas\n",
           blocos, threads_bloco, threads_lancadas);
    printf("Threads ativas: %d | Ociosas: %d (%.1f%%)\n",
           total_apps, threads_ociosas, 100.0 * threads_ociosas / threads_lancadas);
    printf("Thread mais carregada: %d pares (%.4f%% do total)\n",
           apps_maior, 100.0 * apps_maior / total_pares);
    printf("--------------------------------------------------------------------------------\n");

    printf("\nDESEMPENHO E VALIDACAO:\n");
    printf("--------------------------------------------------------------------------------\n");
    printf("Validacao vs CPU: %s (%d divergencias | erro rel. max: %.6f)\n",
           erros == 0 ? "CORRETO" : "DIVERGENTE", erros, max_erro);
    printf("Tempo CPU (ref.): %.3f ms\n", ms_cpu);
    printf("Tempo GPU (H2D / Calculo / D2H): %.3f ms / %.3f ms / %.3f ms\n",
           ms_h2d, ms_gpu, ms_d2h);
    printf("TEMPO MEDIO PARALELO (TOTAL): %.3f ms (%.6f segundos)\n",
           ms_total, ms_total / 1000.0);
    printf("Speedup (total): %.2fx | Speedup (so calculo): %.2fx\n",
           ms_cpu / ms_total, ms_cpu / ms_gpu);
    printf("================================================================================\n");

    // Liberando memoria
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
    free(h_sat_gpu);
    free(h_features);
    free(h_app_cat);

    return 0;
}