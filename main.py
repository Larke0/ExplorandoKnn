



datasets = [
        ('Wine', load_wine()),
        ('Breast Cancer', load_breast_cancer())
        ]

for nome, dataset in datasets:
    x = dataset.data
    y = dataset.target

