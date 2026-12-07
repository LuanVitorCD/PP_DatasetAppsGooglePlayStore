from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
TXT_SAIDA = RAIZ / "dados_playstore.txt"

CAMINHOS_CSV = [
    RAIZ / "googleplaystore.csv",
    RAIZ / "dataset" / "googleplaystore.csv",
]


def localizar_csv() -> Path:
    """Localiza o arquivo googleplaystore.csv na raiz ou na pasta dataset/."""
    for caminho in CAMINHOS_CSV:
        if caminho.exists():
            return caminho
    raise FileNotFoundError(
        "Arquivo 'googleplaystore.csv' nao encontrado na raiz do projeto nem em 'dataset/'."
    )


def parse_size(val) -> float:
    """Converte o tamanho do aplicativo para megabytes (MB)."""
    val = str(val).strip()
    if val.endswith("M"):
        return float(val[:-1])
    if val.endswith("k"):
        return float(val[:-1]) / 1024.0
    return np.nan


def preparar_dados() -> None:
    """Limpa, normaliza e exporta o dataset no formato esperado pelos scripts CUDA."""
    csv_entrada = localizar_csv()

    df = pd.read_csv(csv_entrada)
    df = df[df["Category"] != "1.9"].drop_duplicates().dropna().copy()

    rating = pd.to_numeric(df["Rating"], errors="coerce")
    reviews = np.log1p(pd.to_numeric(df["Reviews"], errors="coerce"))
    size = df["Size"].apply(parse_size)
    size = size.fillna(size.median())
    installs = np.log1p(
        df["Installs"].astype(str).str.replace("+", "", regex=False).str.replace(",", "", regex=False).astype(float)
    )
    price = np.log1p(
        df["Price"].astype(str).str.replace("$", "", regex=False).astype(float)
    )

    features = np.column_stack([rating, reviews, size, installs, price])
    f_min = features.min(axis=0)
    f_max = features.max(axis=0)
    features_norm = (features - f_min) / np.where((f_max - f_min) == 0, 1.0, (f_max - f_min))

    for k in range(5):
        df[f"f{k}"] = features_norm[:, k]

    df["Category"] = df["Category"].astype(str).str.strip().str.replace(" ", "_").str.slice(0, 39)
    categorias_ordenadas = df["Category"].value_counts().index.tolist()
    cat_to_id = {cat: idx for idx, cat in enumerate(categorias_ordenadas)}

    df["cat_id"] = df["Category"].map(cat_to_id)
    df = df.sort_values("cat_id").reset_index(drop=True)

    n_base = len(df)
    num_cats = len(categorias_ordenadas)

    with open(TXT_SAIDA, "w", encoding="utf-8") as f:
        f.write(f"{n_base} {num_cats}\n")
        for c, cat_nome in enumerate(categorias_ordenadas):
            idxs = df.index[df["cat_id"] == c]
            f.write(f"{cat_nome} {int(idxs.min())} {int(idxs.max()) + 1}\n")

        for row in df[["cat_id", "f0", "f1", "f2", "f3", "f4"]].itertuples(index=False):
            f.write(f"{int(row.cat_id)} {row.f0:.6f} {row.f1:.6f} {row.f2:.6f} {row.f3:.6f} {row.f4:.6f}\n")

    print(f"OK! '{TXT_SAIDA.name}' gerado a partir de '{csv_entrada.relative_to(RAIZ)}'.")
    print(f"-> Apps prontos: {n_base} | Categorias: {num_cats} | Maior: {categorias_ordenadas[0]} ({df['cat_id'].value_counts()[0]} apps)")


if __name__ == "__main__":
    preparar_dados()