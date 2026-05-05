import numpy as np
import pandas as pd
from sklearn.datasets import load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

datasets = [
        ('Wine', load_wine()),
        ('Breast Cancer', load_breast_cancer())
        ]


print("--------Parte 1--------")


ks = [1, 3, 5, 7, 9, 15, 21]

train_sizes = [0.10, 0.25, 0.50, 0.75]

num_simulacoes = 10

weights = ['uniform', 'distance']

scaler = StandardScaler()


resultados = []

for nome, dataset in datasets:
    x = dataset.data
    y = dataset.target
    for train_size in train_sizes:
        for k in ks:
            for weight in weights:
                # Verificar se há samples suficiente para a quantidade de n_neighbors, se não, pular
                n_train = int(len(x) * train_size)
                if k > n_train:
                    continue
                lista_acuracias = []

                for i in range(num_simulacoes):

                    # Split e scaling
                    x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=train_size)
                    x_train = scaler.fit_transform(x_train)
                    x_test = scaler.transform(x_test)
                    # Criar modelo com os paramentros
                    knn = KNeighborsClassifier(n_neighbors=k, weights=weight)
                    # Treinar os modelos com os dados
                    knn.fit(x_train, y_train)
                    # Prever os dados de teste
                    y_pred = knn.predict(x_test)
                    # Calcular e guardar dados
                    acuracia = accuracy_score(y_test, y_pred)
                    lista_acuracias.append(acuracia)

                # Calcular estatisticas
                media = np.mean(lista_acuracias)
                desvio = np.std(lista_acuracias)

                resultados.append({
                    'Dataset': nome,
                    'Treino(%)': train_size,
                    'K': k,
                    'Peso': weight,
                    'Média Acurácia': media,
                    'Desvio Padrão': desvio
                })


# Criar dataframe
df = pd.DataFrame(resultados)
# Ordernar
df = df.sort_values(['Dataset', 'Média Acurácia'], ascending = [True,False])
# Exibir no terminal
print(df)
# Criar arquivo de planilha para visualização
df.to_excel('resultados_knn.xlsx', index=False)


print("--------Parte 2--------")


import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.decomposition import PCA


ks = [1, 5, 21]

scaler = StandardScaler()

wine = load_wine()

x = wine.data
y = wine.target
# Escalonar
x = scaler.fit_transform(x)
# Aplicar PCA em duas dimensões
pca = PCA(n_components=2)
x = pca.fit_transform(x)

for k in ks:
    # Criar modelo com os paramentros
    knn = KNeighborsClassifier(n_neighbors=k, weights='distance')
    # Treinar os modelos com os dados
    knn.fit(x, y)

    # Criar malha de pontos cobrindo todo o gráfico
    x_min, x_max = x[:, 0].min() - 1, x[:, 0].max() + 1
    y_min, y_max = x[:, 0].min() - 1, x[:, 0].max() + 1
    xx,yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                        np.arange(y_min, y_max, 0.05))

    # Prever os dados de cada ponto da malha
    Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)


    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.8)
    plt.scatter(x[:, 0], x[:, 1], c=y, cmap=cmap_bold, edgecolor='k', s=40)
    plt.title(f"Fronteiras de Decisão do KNN - K={k}")
    plt.xlabel("Componente Principal 1")
    plt.ylabel("Componente Principal 2")
    plt.savefig(f'fronteira_k{k}.png')
    plt.close()

print("Gráficos gerados!")
