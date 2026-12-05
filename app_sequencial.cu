#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define ARQUIVO_PADRAO "dados_playstore.txt"
#define ARQUIVO_REF_CPU "referencia_cpu.txt"
#define REPETICOES_PADRAO 5
#define MULT_PADRAO 1

#define MAX_CATS 64
#define NUM_FEATURES 5
#define SIGMA 0.25f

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

// Dados globais do dataset
int total_apps = 0;
int num_cats = 0;
float *features = NULL;     // Vetor achatado: total_apps * NUM_FEATURES
int *app_cat = NULL;        // Categoria de cada app
int cat_inicio[MAX_CATS];   // Indice inicial de cada categoria
int cat_fim[MAX_CATS];      // Indice final exclusivo de cada categoria
char nomes_cats[MAX_CATS][40];

// Resultados por app e estatisticas por categoria
float *saturacao = NULL;
double sat_media[MAX_CATS];
double sat_maior[MAX_CATS];
double sat_menor[MAX_CATS];

// Medicao de tempo em milissegundos
double tempo_atual_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

// Le o arquivo pre-processado e expande os dados conforme o multiplicador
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

    // Mantem os apps da mesma categoria contiguos na memoria
    total_apps = n_base * mult;
    features = (float *)malloc((size_t)total_apps * NUM_FEATURES * sizeof(float));
    app_cat = (int *)malloc((size_t)total_apps * sizeof(int));
    saturacao = (float *)malloc((size_t)total_apps * sizeof(float));

    int pos = 0;
    for (int c = 0; c < num_cats; c++) {
        cat_inicio[c] = pos;
        for (int m = 0; m < mult; m++) {
            for (int i = base_ini[c]; i < base_fim[c]; i++) {
                app_cat[pos] = c;
                for (int k = 0; k < NUM_FEATURES; k++) {
                    features[pos * NUM_FEATURES + k] = base_feat[i * NUM_FEATURES + k];
                }
                pos++;
            }
        }
        cat_fim[c] = pos;
    }

    free(base_feat);
    free(base_cat);
    return 1;
}

// Gera dados simulados mantendo os nomes e proporcoes reais das 33 categorias
void gerar_dados_simulados(int mult)
{
    num_cats = 33;
    total_apps = 0;

    for (int c = 0; c < num_cats; c++) {
        total_apps += QTD_PADRAO[c] * mult;
        strncpy(nomes_cats[c], NOMES_PADRAO[c], 39);
        nomes_cats[c][39] = '\0';
    }

    features = (float *)malloc((size_t)total_apps * NUM_FEATURES * sizeof(float));
    app_cat = (int *)malloc((size_t)total_apps * sizeof(int));
    saturacao = (float *)malloc((size_t)total_apps * sizeof(float));

    // Semente fixa para garantir os mesmos dados nos scripts paralelos
    srand(42);

    int pos = 0;
    for (int c = 0; c < num_cats; c++) {
        cat_inicio[c] = pos;
        int qtd = QTD_PADRAO[c] * mult;

        for (int i = 0; i < qtd; i++) {
            app_cat[pos] = c;
            for (int k = 0; k < NUM_FEATURES; k++) {
                features[pos * NUM_FEATURES + k] = (float)rand() / (float)RAND_MAX;
            }
            pos++;
        }
        cat_fim[c] = pos;
    }
}

// Calcula a saturacao (KDE Gaussiano) de um app em relacao a sua categoria
float calcular_saturacao_app(int i, int inicio, int fim)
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

// Processamento sequencial de todas as categorias
void calcular_sequencial(void)
{
    for (int c = 0; c < num_cats; c++) {
        int inicio = cat_inicio[c];
        int fim = cat_fim[c];

        for (int i = inicio; i < fim; i++) {
            saturacao[i] = calcular_saturacao_app(i, inicio, fim);
        }
    }
}

// Consolida media, maior e menor saturacao de cada categoria
void consolidar_estatisticas(void)
{
    for (int c = 0; c < num_cats; c++) {
        int inicio = cat_inicio[c];
        int fim = cat_fim[c];
        int qtd = fim - inicio;

        if (qtd <= 0) {
            sat_media[c] = 0.0;
            sat_maior[c] = 0.0;
            sat_menor[c] = 0.0;
            continue;
        }

        double soma = 0.0;
        double mx = saturacao[inicio];
        double mn = saturacao[inicio];

        for (int i = inicio; i < fim; i++) {
            double s = saturacao[i];
            soma += s;
            if (s > mx) mx = s;
            if (s < mn) mn = s;
        }

        sat_media[c] = soma / qtd;
        sat_maior[c] = mx;
        sat_menor[c] = mn;
    }
}

// Salva tempo e resultados da CPU para validacao e speedup nos scripts CUDA
void salvar_referencia_cpu(double tempo_medio_ms)
{
    FILE *fp = fopen(ARQUIVO_REF_CPU, "w");
    if (fp == NULL)
        return;

    fprintf(fp, "%d %.6f\n", total_apps, tempo_medio_ms);
    for (int i = 0; i < total_apps; i++) {
        fprintf(fp, "%.6f\n", saturacao[i]);
    }
    fclose(fp);
}

int main(int argc, char *argv[])
{
    const char *arquivo = (argc > 1) ? argv[1] : ARQUIVO_PADRAO;
    int mult = (argc > 2) ? atoi(argv[2]) : MULT_PADRAO;
    int repeticoes = (argc > 3) ? atoi(argv[3]) : REPETICOES_PADRAO;

    if (mult < 1) mult = 1;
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

    // Medindo o tempo sequencial
    double soma_ms = 0.0;
    for (int r = 0; r < repeticoes; r++) {
        double t0 = tempo_atual_ms();
        calcular_sequencial();
        double t1 = tempo_atual_ms();
        soma_ms += (t1 - t0);
    }
    double tempo_medio_ms = soma_ms / repeticoes;

    consolidar_estatisticas();
    salvar_referencia_cpu(tempo_medio_ms);

    // Contando total de comparacoes (pares)
    long long total_pares = 0;
    for (int c = 0; c < num_cats; c++) {
        long long qtd = cat_fim[c] - cat_inicio[c];
        total_pares += qtd * qtd;
    }

    // =====================================================
    // RESULTADOS
    // =====================================================
    printf("================================================================================\n");
    printf("                  ANALISE DE DADOS - GOOGLE PLAY STORE\n");
    printf("                        PROCESSAMENTO SEQUENCIAL\n");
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
        long long qtd = cat_fim[c] - cat_inicio[c];
        long long pares = qtd * qtd;
        printf("%-20s %8lld %12lld %10.2f %10.2f %10.2f\n",
               nomes_cats[c], qtd, pares, sat_media[c], sat_maior[c], sat_menor[c]);
    }
    printf("--------------------------------------------------------------------------------\n");

    printf("\nTEMPO MEDIO SEQUENCIAL: %.3f ms (%.6f segundos)\n",
           tempo_medio_ms, tempo_medio_ms / 1000.0);
    printf("Referencia salva em: %s\n", ARQUIVO_REF_CPU);
    printf("================================================================================\n");

    // Liberando memoria
    free(features);
    free(app_cat);
    free(saturacao);

    return 0;
}