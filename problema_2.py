#Em caso de problema no repositório, por favor consultar no Google Colab, através do link abaixo:
# https://colab.research.google.com/drive/1JdC7eNjvWbOnuyT6Njkv_HbMLcJIufhw?usp=sharing
#Lembrar de que, caso vá consultar no colab, subir os respectivos csv (base de dados) para cada problema.


import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go



class Regressao_Linear_Multipla:
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.beta = None
        self.N = X.shape[0]

    def fit(self):
        self.X = np.column_stack((np.ones(self.N), self.X))
        self.beta = np.linalg.pinv(self.X.T @ self.X) @ self.X.T @ self.y

    def predict(self, X_novo):
        X_novo = np.column_stack((np.ones(X_novo.shape[0]), X_novo))
        return X_novo @ self.beta


# Carregamento do dataset
dados    = np.loadtxt("dose_radiacao_expandido.csv", delimiter=",", skiprows=1)
dose     = dados[:, 1]  # variavel resposta
corrente = dados[:, 2]  # preditor 1
tempo    = dados[:, 3]  # preditor 2

# Treinamento
X = np.column_stack((corrente, tempo))
modelo = Regressao_Linear_Multipla(X, dose)
modelo.fit()
y_pred = modelo.predict(X)

print(f"Intercepto: {modelo.beta[0]:.4f}")
print(f"Coef. Corrente: {modelo.beta[1]:.4f}")
print(f"Coef. Tempo: {modelo.beta[2]:.4f}")
print(f"\nEquação: Dose = {modelo.beta[0]:.4f} + {modelo.beta[1]:.4f}*Corrente + {modelo.beta[2]:.4f}*Tempo")

# Gráfico 3D — plano de regressão
corrente_grid, tempo_grid = np.meshgrid(
    np.linspace(corrente.min(), corrente.max(), 30),
    np.linspace(tempo.min(), tempo.max(), 30)
)
dose_grid = modelo.beta[0] + modelo.beta[1]*corrente_grid + modelo.beta[2]*tempo_grid

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(projection="3d")
ax.scatter(corrente, tempo, dose, color="red", s=25, label="Dados reais")
ax.plot_surface(corrente_grid, tempo_grid, dose_grid, alpha=0.4, color="blue")
ax.set_xlabel("Corrente (mAmp)")
ax.set_ylabel("Tempo (min)")
ax.set_zlabel("Dose (rad)")
ax.set_title("Regressão Linear Múltipla")
plt.legend()
plt.tight_layout()
plt.show()

# Gráfico 3D interativo — Plotly
fig2 = go.Figure()
fig2.add_scatter3d(x=corrente, y=tempo, z=dose, mode="markers",
                   marker=dict(color="red", size=4), name="Dados reais")
fig2.add_scatter3d(x=corrente, y=tempo, z=y_pred, mode="markers",
                   marker=dict(color="green", size=4), name="Previstos")
fig2.add_surface(x=corrente_grid, y=tempo_grid, z=dose_grid,
                 opacity=0.5, showscale=False)
fig2.update_layout(title="Regressão Linear Múltipla — Dose de Radiação",
                   scene=dict(xaxis_title="Corrente (mAmp)",
                              yaxis_title="Tempo (min)",
                              zaxis_title="Dose (rad)"))
fig2.show()

"""Item B

"""

dosePrevista = modelo.predict(np.array([[15, 5]]))
print(f"Dose que será prevista = {dosePrevista[0]:.4f} rad")

"""Item C"""

def r2_score(y_real, y_pred):
    return 1 - np.sum((y_real - y_pred)**2) / np.sum((y_real - np.mean(y_real))**2)

r2 = r2_score(dose, y_pred)
print(f"R² = {r2:.6f}")
print(f"O modelo explica {r2*100:.2f}% da variabilidade da Dose de Radiação.")

"""Item D"""

def r2_ajustado(y_real, y_pred, p):
    n = len(y_real)
    return 1 - (1 - r2_score(y_real, y_pred)) * (n - 1) / (n - p - 1)

r2_adj = r2_ajustado(dose, y_pred, p=2)
print(f"R² = {r2:.6f}")
print(f"R² Ajustado = {r2_adj:.6f}")
print("\nO R² ajustado penaliza variáveis que não contribuem para o modelo.")
print("A diferença mínima entre R² e R² ajustado confirma que Corrente")
print("e Tempo são preditores relevantes.")

"""Item E"""

class LinearRegression:
    def __init__(self, x, y):
        self.x = np.array(x)
        self.y = np.array(y)
        self.b0 = self.b1 = None

    def fit(self):
        xb, yb = np.mean(self.x), np.mean(self.y)
        self.b1 = np.sum((self.x - xb) * (self.y - yb)) / np.sum((self.x - xb)**2)
        self.b0 = yb - self.b1 * xb

    def predict(self, x_novo):
        return self.b0 + self.b1 * np.array(x_novo)


modelo_alt = LinearRegression(corrente, dose)
modelo_alt.fit()
y_pred_alt = modelo_alt.predict(corrente)

r2_alt  = r2_score(dose, y_pred_alt)
print(f"Modelo apenas Corrente → R² = {r2_alt:.4f}")
print(f"Modelo completo        → R² = {r2:.4f}")
print("\nConclusão: o Tempo é fundamental. Sem ele o modelo explica apenas")
print(f"{r2_alt*100:.1f}% da variação, contra {r2*100:.1f}% do modelo completo.")

# Gráfico comparativo de R² e RMSE
def rmse(y_real, yp): return np.sqrt(np.mean((y_real - yp)**2))

nomes  = ["Completo\n(Cor+Tempo)", "Só Corrente"]
r2s    = [r2, r2_alt]
rmses  = [rmse(dose, y_pred), rmse(dose, y_pred_alt)]
cores  = ["#2196F3", "#FF5722"]

fig3, eixos = plt.subplots(1, 2, figsize=(10, 4))
for ax, vals, rotulo in zip(eixos, [r2s, rmses], ["R²", "RMSE (rad)"]):
    barras = ax.bar(nomes, vals, color=cores, edgecolor="k")
    ax.set_ylabel(rotulo)
    ax.set_title(f"Comparação — {rotulo}")
    for b, v in zip(barras, vals):
        ax.text(b.get_x() + b.get_width()/2, v * 1.02, f"{v:.4f}", ha="center", fontsize=9)
plt.tight_layout()
plt.show()

"""Item F"""

class Regressao_Linear_Multipla_Sem_Intercepto:
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.beta = None

    def fit(self):
        self.beta = np.linalg.pinv(self.X.T @ self.X) @ self.X.T @ self.y

    def predict(self, X_novo):
        return X_novo @ self.beta


modelo_zi = Regressao_Linear_Multipla_Sem_Intercepto(X, dose)
modelo_zi.fit()
y_pred_zi = modelo_zi.predict(X)

r2_zi   = r2_score(dose, y_pred_zi)
rmse_zi = rmse(dose, y_pred_zi)

print(f"Coef. Corrente (β1) : {modelo_zi.beta[0]:.4f}")
print(f"Coef. Tempo    (β2) : {modelo_zi.beta[1]:.4f}")
print(f"\n{'Métrica':<10} {'Com Intercepto':>16} {'Sem Intercepto':>16}")
print(f"{'-'*44}")
print(f"{'R²':<10} {r2:>16.4f} {r2_zi:>16.4f}")
print(f"{'RMSE':<10} {rmse(dose, y_pred):>16.4f} {rmse_zi:>16.4f}")
print("\nO modelo COM intercepto é preferível: maior R² e menor RMSE.")

"""Item H"""

def mae(y_real, yp): return np.mean(np.abs(y_real - yp))
def mse(y_real, yp): return np.mean((y_real - yp)**2)

print(f"\n{'Métrica':<8} {'Modelo Completo':>18} {'Só Corrente':>14}")
print(f"{'-'*42}")
for nome, fn in [("MSE", mse), ("RMSE", rmse), ("MAE", mae)]:
    print(f"{nome:<8} {fn(dose, y_pred):>18.4f} {fn(dose, y_pred_alt):>14.4f}")

print("\nMSE  — penaliza erros grandes (quadrático).")
print("RMSE — mesma unidade da resposta (rad).")
print("MAE  — mais robusto a outliers.")

# Tabela de resíduos
print(f"\n{'i':>5} {'yi (obs)':>12} {'ŷi (ajust)':>12} {'ei (res)':>12}")
print("-" * 45)
for i, (yi, yhi) in enumerate(zip(dose, y_pred)):
    print(f"{i+1:>5} {yi:>12.4f} {yhi:>12.4f} {yi - yhi:>12.4f}")

# Gráfico de resíduos
residuos = dose - y_pred
fig4, eixos = plt.subplots(1, 2, figsize=(11, 4))
eixos[0].scatter(y_pred, residuos, color="steelblue", edgecolors="k", s=30)
eixos[0].axhline(0, color="red", linestyle="--")
eixos[0].set_xlabel("Valores ajustados (ŷ)")
eixos[0].set_ylabel("Resíduos (e)")
eixos[0].set_title("Resíduos vs Valores Ajustados")
eixos[1].hist(residuos, bins=10, color="steelblue", edgecolor="k")
eixos[1].set_xlabel("Resíduo")
eixos[1].set_ylabel("Frequência")
eixos[1].set_title("Distribuição dos Resíduos")
plt.tight_layout()
plt.show()