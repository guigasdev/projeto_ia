#Em caso de problema no repositório, por favor consultar no Google Colab, através do link abaixo:
# https://colab.research.google.com/drive/1I4VmS1POf87Wt-A2fw_v6rzslrKZj4xa?usp=sharing
#Lembrar de que, caso vá consultar no colab, subir os respectivos csv (base de dados) para cada problema.

import csv
import numpy as np

caminho = 'qb_2004.csv'

def carregar_dados_qb(caminho):
    meta = []
    with open(caminho, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)  # Jogador,Time,Jardas_por_Tentativa,Pontos_Feitos
        for row in reader:
            if not row:
                continue
            jogador = row[0].strip()
            time    = row[1].strip()
            x = float(row[2].replace(',', '.'))
            y = float(row[3].replace(',', '.'))
            meta.append({'Jogador': jogador, 'Time': time, 'x': x, 'y': y})
    X = np.array([m['x'] for m in meta], dtype=float)
    Y = np.array([m['y'] for m in meta], dtype=float)
    return X, Y, meta

X, Y, META = carregar_dados_qb(caminho)

print(f"Total de observações: {len(X)}")
print("Amostra (5 primeiras linhas):")
for i in range(min(5, len(X))):
    print(f"  {i+1:02d}) x={X[i]:.2f}, y={Y[i]:.1f} — {META[i]['Jogador']} ({META[i]['Time']})")

import math

class LinearRegression:
    def __init__(self, x, y):
        self.x = np.array(x, dtype=float)
        self.y = np.array(y, dtype=float)
        self.b0 = None  # intercepto
        self.b1 = None  # inclinação
        self.fitted_ = None
        self.residuals_ = None
        self.r2_ = None
        self.rmse_ = None
        self.xbar_ = None
        self.ybar_ = None

    def fit(self):
        self.xbar_ = float(np.mean(self.x))
        self.ybar_ = float(np.mean(self.y))
        sxx = float(np.sum((self.x - self.xbar_)**2))
        sxy = float(np.sum((self.x - self.xbar_) * (self.y - self.ybar_)))
        self.b1 = sxy / sxx
        self.b0 = self.ybar_ - self.b1 * self.xbar_
        # ajustados e resíduos
        self.fitted_ = self.predict(self.x)
        self.residuals_ = self.y - self.fitted_
        # métricas auxiliares
        sst = float(np.sum((self.y - self.ybar_)**2))
        sse = float(np.sum((self.y - self.fitted_)**2))
        self.r2_ = 1 - sse/sst
        self.rmse_ = math.sqrt(np.mean((self.y - self.fitted_)**2))
        return self.fitted_

    def predict(self, x_new):
        x_new = np.array(x_new, dtype=float)
        return self.b0 + self.b1 * x_new

    def summary(self, casas=6):
        print(f"Modelo:  y = {self.b0:.{casas}f} + {self.b1:.{casas}f} * x")
        print(f"Intercepto (b0): {self.b0:.{casas}f}")
        print(f"Inclinação (b1): {self.b1:.{casas}f}")
        if self.r2_ is not None:
            print(f"R² (auxiliar):   {self.r2_:.{casas}f}")
        if self.rmse_ is not None:
            print(f"RMSE (auxiliar): {self.rmse_:.{casas}f}")

# Aqui treinamos o modelo e já mostrando o intercepto e a inclinação pedidos no item (a).

modelo = LinearRegression(X, Y)
_ = modelo.fit()

print("(A) Estimativas por Mínimos Quadrados")
modelo.summary(casas=6)  # mude para 3 se quiser números mais redondos
b0, b1 = modelo.b0, modelo.b1

print("\n(B) Previsão para x = 7.5")
yhat_7_5 = float(modelo.predict([7.5])[0])
print(f"ŷ(7.5) = {yhat_7_5:.6f}")

print("\n(C) Mudança esperada para diminuição de 1 jarda")
delta_menos_1 = -b1
print(f"Δy (x→x-1) = {delta_menos_1:.6f}")

print("\n(D) Para x = 7.21")
x_target = 7.21
yhat_7_21 = float(modelo.predict([x_target])[0])
print(f"ŷ(7.21) = {yhat_7_21:.6f}")

tol = 1e-9
achados = []
for info, y_obs in zip(META, Y):
    if abs(info['x'] - x_target) < tol:
        e = float(y_obs - yhat_7_21)
        achados.append((info['Jogador'], info['Time'], float(y_obs), e))

if achados:
    print("Jogadores com x= 7.21 e seus resíduos:")
    for j, t, yobs, e in achados:
        print(f"  {j} ({t}): Y (OBSERVÁVEL) = {yobs:.3f}, resíduo = {e:.6f}")
else:
    print("Nenhuma observação com x exatamente 7.21 encontrada.")

# Tabela de resíduos completa (em memória)
tabela_residuos = []
for info, y_hat, e in zip(META, modelo.fitted_, modelo.residuals_):
    tabela_residuos.append({
        'Jogador': info['Jogador'],
        'Time': info['Time'],
        'x (J/T)': float(info['x']),
        'y (Pontos)': float(info['y']),
        'ŷ (Ajustado)': float(y_hat),
        'e (Resíduo)': float(e),
    })

print("Primeiras 10 linhas da tabela de resíduos:")
for i, row in enumerate(tabela_residuos[:10], start=1):
    print(f"{i:02d}) {row}")

import matplotlib.pyplot as plt

plt.figure(figsize=(7,5))
plt.scatter(modelo.fitted_, modelo.residuals_, color='#ff7f0e')
plt.axhline(0, color='black', linewidth=1)
plt.xlabel('Valores ajustados (ŷ)')
plt.ylabel('Resíduos (e)')
plt.title('Resíduos vs. Valores Ajustados')
plt.show()

plt.figure(figsize=(7,5))
plt.hist(modelo.residuals_, bins=10, color='#2ca02c', edgecolor='black')
plt.xlabel('Resíduo')
plt.ylabel('Frequência')
plt.title('Distribuição dos Resíduos')
plt.show()

x_min, x_max = float(np.min(X)), float(np.max(X))
x_line = np.array([x_min, x_max], dtype=float)
y_line = modelo.predict(x_line)



plt.figure(figsize=(7,5))
plt.scatter(X, Y, color='#1f77b4', label='Observações')
plt.plot(x_line, y_line, color='#d62728', label='Reta ajustada')
plt.xlabel('Jardas por Tentativa (x)')
plt.ylabel('Pontos Feitos (y)')
plt.title('QB 2004: Pontos vs. Jardas/Tentativa (Reta Ajustada)')
plt.legend()
plt.show()

## (e) Realize uma análise de resíduos para verificar as suposições do modelo de regressão.
##Para isso, siga os seguintes passos:


xbar = float(np.mean(X))
ybar = float(np.mean(Y))
sxx  = float(np.sum((X - xbar)**2))
sxy  = float(np.sum((X - xbar)*(Y - ybar)))
b1   = sxy / sxx
b0   = ybar - b1 * xbar

print("Variáveis para (e) disponíveis.")
print(f"b0 = {b0:.6f}, b1 = {b1:.6f}, n = {len(X)}")

# valores ajustados ŷi
y_hat = b0 + b1 * X

print("Primeiros 10 valores ajustados (ŷ):")
for i in range(min(10, len(y_hat))):
    print(f"{i+1:02d}) ŷ = {y_hat[i]:.6f}")

# resíduos ei = yi - ŷi
e = Y - y_hat

print("Primeiros 10 resíduos (e = y - ŷ):")
for i in range(min(10, len(e))):
    print(f"{i+1:02d}) e = {e[i]:.6f}")

# Tabela (i, y_obs, y_hat, residuo)
linhas_para_mostrar = 10
print(f"{'#':>3}  {'y_obs':>10}  {'y_hat':>10}  {'residuo':>10}")
for i in range(min(linhas_para_mostrar, len(Y))):
    print(f"{i+1:>3}  {Y[i]:>10.3f}  {y_hat[i]:>10.3f}  {e[i]:>10.3f}")