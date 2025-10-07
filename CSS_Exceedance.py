import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PyQt5.QtGui import QDoubleValidator
import matplotlib.ticker as mticker
import pandas as pd
import re

def anotar_TR(ax, objetivo, x, y, redondeo_anos=10, color='k'):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # 1) Ordenar y filtrar no finitos y x<=0 (ejes log)
    m = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[m], y[m]
    if x.size < 2:
        return np.nan, np.nan, np.nan  # sin datos suficientes

    # 2) Evitar log10(0): elevar y a un epsilon positivo
    ypos = y[y > 0]
    if ypos.size == 0:
        # todo es 0 -> fija un epsilon pequeño
        eps = 1e-12
    else:
        eps = max(1e-12, ypos.min()*0.5)   # mitad del mínimo positivo
    y_safe = np.clip(y, eps, None)        # reemplaza ceros por eps

    # 3) Asegurar objetivo dentro del rango de x
    q = float(np.clip(objetivo, x.min(), x.max()))

    # 4) Interpolación en espacio log–log
    logy_q = np.interp(np.log10(q), np.log10(x), np.log10(y_safe))
    lam_q  = max(10.0**logy_q, eps)       # nunca <= 0

    # 5) Periodo de retorno con guarda anti-inf
    TR = 1.0/lam_q
    if not np.isfinite(TR):
        TR = 1.0/eps
    TR_r = int(np.round(TR / redondeo_anos) * redondeo_anos)

    # 6) Dibujo: punto + líneas punteadas + flecha sólida izquierda→derecha
    ax.scatter([q], [lam_q], s=28, zorder=5, facecolors='white', edgecolors=color, linewidths=1.2)
    y0, y1 = ax.get_ylim()
    ybot = min(y0, y1)
    ax.plot([q, q], [lam_q, ybot], ls='--', lw=1.4, alpha=0.9, color=color)
    xr = q * 1.20
    yr = lam_q * 1.30
    ax.annotate(f"TR ≈ {TR_r} yr",
                xy=(q, lam_q),
                xytext=(xr, yr),
                textcoords="data",
                ha="left", va="center")
    return lam_q, TR, TR_r

def pos_min_max(arr, eps=1e-12):
    """Devuelve (min_pos, max_pos) ignorando NaN/Inf y valores <= 0."""
    a = np.asarray(arr, float).ravel()
    a = a[np.isfinite(a) & (a > 0)]
    if a.size == 0:
        return eps, 10*eps
    mn, mx = float(a.min()), float(a.max())
    # Garantiza anchura mínima de 1 década para que el log no colapse
    if mx/mn < 10:
        c = np.sqrt(10.0/(mx/mn))
        mn /= c
        mx *= c
    mn = max(mn, eps)
    return mn, mx

def clamp(val, lo, hi):
    try:
        x = float(val)
    except:
        return lo
    return max(lo, min(x, hi))

def log_ticks_sparse(xmin, xmax, max_labels=4):
    """Devuelve potencias de 10 espaciadas para no saturar el eje x."""
    pmin = int(np.floor(np.log10(xmin)))
    pmax = int(np.ceil(np.log10(xmax)))
    n_dec = pmax - pmin + 1
    step = max(1, int(np.ceil(n_dec / max_labels)))  # salta décadas si hace falta
    return [10.0**p for p in range(pmin, pmax+1, step)]

# -------------------------------------------------
# 1) Parámetros desde la UI
# -------------------------------------------------
InputCSSFile_3 = self.ui.InputCSSFile_3.text()
t_min_lim = float(self.ui.t_min_3.text())
SDR_lim = float(self.ui.SDR_limit_3.text())

# -------------------------------------------------
# 2) Leer archivo principal (Test_Run_Earthquake)
#    Asumimos que es un archivo separado por espacios``
# -------------------------------------------------
file_path = 'CSS/' + InputCSSFile_3 + '_Test_Run_Earthquake.txt'
# Cargamos todo como string para luego separar columnas
data = np.loadtxt(file_path, dtype=str)

# Quitar comas de todos los elementos
data = np.char.replace(data, ",", "")

# Columnas según tu definición
# 0: HZ, 1: RSN, 2: Time after, 3: Time acc,
# 4: SDR, 5: T_final, 6: Residual
HZ        = data[:, 0].astype(float)
RSN       = data[:, 1]                # queda como string
Time_after= data[:, 2].astype(float)
Time_acc  = data[:, 3].astype(float)
SDR       = data[:, 4].astype(float)
T_final   = data[:, 5].astype(float)
Residual  = data[:, 6].astype(float)

# RSN_number: extraer dígitos del string "RSNxxxx"
RSN_number = np.array([int(re.search(r'RSN(\d{7})_', r).group(1)) for r in RSN])
# -------------------------------------------------
# 3) Leer archivos de una columna
# -------------------------------------------------
SDR_max  = np.loadtxt('CSS/' + InputCSSFile_3 + '_SDR_max.txt')
Sa_max   = np.loadtxt('CSS/' + InputCSSFile_3 + '_Sa_max.txt')
RDR_max  = np.loadtxt('CSS/' + InputCSSFile_3 + '_RDR_max.txt')
VuVn_max = np.loadtxt('CSS/' + InputCSSFile_3 + '_VuVn_max.txt')
SDR_Floor_max = np.loadtxt('CSS/' + InputCSSFile_3 + '_SDR.txt')
PhRot_Col_max = np.loadtxt('CSS/' + InputCSSFile_3 + '_PhRot1_Col_max.txt')
Rot_Col_max  = np.max(PhRot_Col_max, axis=1)

# PFA: N x 4 → máximo por fila
PFA_data = np.loadtxt('CSS/' + InputCSSFile_3 + '_PFA.txt')
PFA_max  = np.max(PFA_data, axis=1) / g

Alpha_Floor_max = (SDR_Floor_max.T/RDR_max).T
Alpha_max  = np.max(Alpha_Floor_max, axis=1)

# -------------------------------------------------
# 4) Leer Rates (HZ, RSN_number, Rate)
# -------------------------------------------------
file_rate = 'CSS/' + InputCSSFile_3 + '_CS.out1'
with open(file_rate, 'r') as file:
    lines = file.readlines()
data = [line.split() for line in lines[5:]]  
df_rates_crustal = pd.DataFrame(data[1:], columns=data[0])
df_rates_crustal = df_rates_crustal[['HazLevel', 'RSN', 'Rate', 'Mag', 'Rrup']]
df_rates_crustal['HazLevel'] = df_rates_crustal['HazLevel'].astype(int)
df_rates_crustal['RSN'] = df_rates_crustal['RSN'].astype(int)
df_rates_crustal['Rate'] = df_rates_crustal['Rate'].astype(float)
df_rates_crustal['Mag'] = df_rates_crustal['Mag'].astype(float)
df_rates_crustal['Rrup'] = df_rates_crustal['Rrup'].astype(float)

HZ_rate         = df_rates_crustal['HazLevel'].to_numpy()
RSN_number_rate = df_rates_crustal['RSN'].to_numpy()
Rate            = df_rates_crustal['Rate'].to_numpy()

# -------------------------------------------------
# 5) Match por (HZ, RSN_number)
# -------------------------------------------------
Rates_V = np.full_like(SDR, np.nan, dtype=float)

for i in range(len(RSN_number)):
    mask = (RSN_number_rate == RSN_number[i]) & (HZ_rate == HZ[i])
    if np.any(mask):
        Rates_V[i] = Rate[mask][0]

# ================= AJUSTE DE TASAS POR HZ (sin pandas) =================
# Condición de comprobación (0.0/1.0) – usa el umbral leído de la UI
t_min = Time_after / Time_acc
comprobacion = np.where(((t_min < t_min_lim / 100) & (SDR >= SDR_lim)) | (t_min >= t_min_lim / 100), 1.0, 0.0)

# Sumas por HZ con bincount (groupby numpy)
hz_vals, inv = np.unique(HZ.astype(int), return_inverse=True)  # 'inv' mapea cada fila al índice de hz_vals
sum_rates_by_hz = np.bincount(inv, weights=Rates_V,                 minlength=hz_vals.size)
sum_rri_by_hz   = np.bincount(inv, weights=comprobacion * Rates_V,  minlength=hz_vals.size)

# Rate per Hazard Level = Σ(Rate que cumple) / Σ(Rate) por HZ
rate_per_hz = np.divide(
    sum_rri_by_hz, sum_rates_by_hz,
    out=np.zeros_like(sum_rri_by_hz, dtype=float),
    where=sum_rates_by_hz > 0
)
# Rate_adjusted por registro = Rate * comprobación / RPHL(HZ de la fila)
rph_rec   = rate_per_hz[inv]
Rates_adj = np.divide(
    Rates_V * comprobacion, rph_rec,
    out=np.zeros_like(Rates_V), where=rph_rec > 0
)

# Nota: las filas que no cumplen quedan con 0; y si en un HZ nadie cumple, todo queda 0 (sin NaN/inf)
# =======================================================================

# Límites por EDP a partir de los datos (los mismos arrays que usas en mask_*)
x1_min, x1_max = pos_min_max(SDR)           # SDR_max
x2_min, x2_max = pos_min_max(Sa_max)        # (tu 2da curva usa Sa_max en el código)
x3_min, x3_max = pos_min_max(VuVn_max)      # Vu/Vn
x4_min, x4_max = pos_min_max(PFA_max)       # PFA
x5_min, x5_max = pos_min_max(Rot_Col_max)   # θmax^Col
x6_min, x6_max = pos_min_max(Alpha_max)     # αmax

# Umbrales en logspace usando esos límites
Col_comparacion_1 = np.logspace(np.log10(x1_min), np.log10(x1_max), 500)
Col_comparacion_2 = np.logspace(np.log10(x2_min), np.log10(x2_max), 500)
Col_comparacion_3 = np.logspace(np.log10(x3_min), np.log10(x3_max), 500)
Col_comparacion_4 = np.logspace(np.log10(x4_min), np.log10(x4_max), 500)
Col_comparacion_5 = np.logspace(np.log10(x5_min), np.log10(x5_max), 500)
Col_comparacion_6 = np.logspace(np.log10(x6_min), np.log10(x6_max), 500)
# Validadores en las QLineEdit (impiden escribir fuera del rango)
for name, lo, hi in [
    ('SDR_th',     x1_min, x1_max),
    ('Vb_W_th',    x2_min, x2_max),
    ('Vu_Vn_th',   x3_min, x3_max),
    ('PFA_th',     x4_min, x4_max),
    ('Rot_Col_th', x5_min, x5_max),
    ('Alpha_th',   x6_min, x6_max),
]:
    le = getattr(self.ui, name)
    v  = QDoubleValidator(lo, hi, 6, le)
    v.setNotation(QDoubleValidator.StandardNotation)
    le.setValidator(v)

# Leer y recortar (por si viene de archivo/portapapeles)
SDR_th      = clamp(self.ui.SDR_th.text(),      x1_min, x1_max)
Vb_W_th     = clamp(self.ui.Vb_W_th.text(),     x2_min, x2_max)
Vu_Vn_th    = clamp(self.ui.Vu_Vn_th.text(),    x3_min, x3_max)
PFA_th      = clamp(self.ui.PFA_th.text(),      x4_min, x4_max)
Rot_Col_th  = clamp(self.ui.Rot_Col_th.text(),  x5_min, x5_max)
Alpha_th    = clamp(self.ui.Alpha_th.text(),    x6_min, x6_max)

# (Opcional) reflejar recorte en la UI
self.ui.SDR_th.setText(f"{SDR_th:.4g}")
self.ui.Vb_W_th.setText(f"{Vb_W_th:.4g}")
self.ui.Vu_Vn_th.setText(f"{Vu_Vn_th:.4g}")
self.ui.PFA_th.setText(f"{PFA_th:.4g}")
self.ui.Rot_Col_th.setText(f"{Rot_Col_th:.4g}")
self.ui.Alpha_th.setText(f"{Alpha_th:.4g}")

# --- PREPARAR ARRAYS N x 1 y 1 x M PARA BROADCASTING ---
SDR_vals        = SDR.reshape(-1, 1).astype(float)       # N x 1
Sa_vals         = Sa_max.reshape(-1, 1).astype(float)    # N x 1
PFA_vals        = PFA_max.reshape(-1, 1).astype(float)    # N x 1
VuVn_vals       = VuVn_max.reshape(-1, 1).astype(float) # N x 1
Rot_Col_vals    = Rot_Col_max.reshape(-1, 1).astype(float) # N x 1
Alpha_vals      = Alpha_max.reshape(-1, 1).astype(float) # N x 1
Rates_vals      = Rates_adj.reshape(-1, 1).astype(float)

ths_1        = Col_comparacion_1.reshape(1, -1)       # 1 x M
ths_2        = Col_comparacion_2.reshape(1, -1)       # 1 x M
ths_3        = Col_comparacion_3.reshape(1, -1)       # 1 x M
ths_4        = Col_comparacion_4.reshape(1, -1)       # 1 x M
ths_5        = Col_comparacion_5.reshape(1, -1)       # 1 x M
ths_6        = Col_comparacion_6.reshape(1, -1)

# --- MÁSCARA DE CUMPLIMIENTO: SDR > umbral (N x M) ---
mask_1 = SDR_vals > ths_1
mask_2 = Sa_vals > ths_2
mask_3 = VuVn_vals > ths_3
mask_4 = PFA_vals > ths_4
mask_5 = Rot_Col_vals > ths_5
mask_6 = Alpha_vals > ths_6

# --- MATRIZ CON Rates DONDE CUMPLE Y NaN DONDE NO (N x M) ---
mat_1 = np.where(mask_1, Rates_vals, np.nan)
mat_2 = np.where(mask_2, Rates_vals, np.nan)
mat_3 = np.where(mask_3, Rates_vals, np.nan)
mat_4 = np.where(mask_4, Rates_vals, np.nan)
mat_5 = np.where(mask_5, Rates_vals, np.nan)
mat_6 = np.where(mask_6, Rates_vals, np.nan) 

# --- SUMA POR COLUMNA (M,) IGNORANDO NaN ---
sumatoria_1 = np.nansum(mat_1, axis=0)      # (M,)
sumatoria_1 = sumatoria_1 / 2.0           # (M,)
sumatoria_2 = np.nansum(mat_2, axis=0)      # (M,)
sumatoria_2 = sumatoria_2 / 2.0           # (M,)    
sumatoria_3 = np.nansum(mat_3, axis=0)      # (M,)
sumatoria_3 = sumatoria_3 / 2.0           # (M,)
sumatoria_4 = np.nansum(mat_4, axis=0)      # (M,)
sumatoria_4 = sumatoria_4 / 2.0           # (M,)
sumatoria_5 = np.nansum(mat_5, axis=0)      # (M,)
sumatoria_5 = sumatoria_5 / 2.0           # (M,)    
sumatoria_6 = np.nansum(mat_6, axis=0)      # (M,)
sumatoria_6 = sumatoria_6 / 2.0           # (M,)

# --- SALIDA FINAL (arrays NumPy) ---
valores_sumatoria_1 = sumatoria_1       # (M,)
valores_sumatoria_2 = sumatoria_2       # (M,)
valores_sumatoria_3 = sumatoria_3       # (M,)
valores_sumatoria_4 = sumatoria_4       # (M,)
valores_sumatoria_5 = sumatoria_5       # (M,)
valores_sumatoria_6 = sumatoria_6       # (M,)

# Configuración global que afecta también a la figura de Qt
ancho, alto = 8, 7
sns.set_style('whitegrid')
plt.rcParams.update({
    "figure.figsize": (ancho/2.54, alto/2.54),  # cm → pulgadas
    "font.family": "serif",
    "font.size": 10
})

# Ahora trabajas directamente sobre el canvas de Qt
fig1 = self.ui.SDR_Risk_CSS_Exceedance.canvas.figure
fig1.clear()
ax1 = fig1.add_subplot(111)

sns.set_style('ticks')
ax1.plot(Col_comparacion_1, valores_sumatoria_1, color='black', linewidth=2)
ax1.set_xlabel(r'$SDR_{max}$ [%]', fontdict={'fontsize': 9, 'fontname': 'serif', 'fontweight': 'bold'})
ax1.set_ylabel('Annual frequency \n of exceedance', fontdict={'fontsize': 9, 'fontname': 'serif', 'fontweight': 'bold'})
ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlim([x1_min, x1_max])
ax1.set_xticks(log_ticks_sparse(x1_min, x1_max, max_labels=4))
ax1.get_xaxis().set_major_formatter(mticker.LogFormatterMathtext())
ax1.set_yticks(ticks = [1e-6,1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
ax1.set_yticklabels(labels = ['$10^{-6}$','$10^{-5}$', '$10^{-4}$', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$'] , fontdict={'fontsize': 9, 'fontname': 'serif'})
ax1.set_ylim([1e-5,1e-1])
ax1.grid(visible = True, which='minor', axis = 'both', alpha = 0.15)
ax1.grid(visible = True, which='major', axis = 'both', alpha = 0.7)

# --- NUEVO: elegir SDR objetivo (en %) y anotar TR ---
lam_q, TR, TR_r = anotar_TR(ax1, SDR_th, Col_comparacion_1, valores_sumatoria_1,
                            redondeo_anos=10, color='tab:blue')

fig1.subplots_adjust(wspace=0.1, hspace=0.125, left=0.23, bottom=0.15, right=0.94, top=0.92)
fig1.savefig('Risk_curve_slab.svg', dpi=1000, facecolor='w', edgecolor='k',
        orientation='portrait',  format='svg',)
self.ui.SDR_Risk_CSS_Exceedance.canvas.draw()
self.ui.SDR_Risk_CSS_Exceedance.canvas.show()

sns.set_style('whitegrid')
plt.rcParams.update({
    "figure.figsize": (ancho/2.54, alto/2.54),  # cm → pulgadas
    "font.family": "serif",
    "font.size": 10
})

# Ahora trabajas directamente sobre el canvas de Qt
fig2 = self.ui.Vb_W_Risk_CSS_Exceedance.canvas.figure
fig2.clear()
ax2 = fig2.add_subplot(111)

sns.set_style('ticks')
ax2.plot(Col_comparacion_2, valores_sumatoria_2, color='black', linewidth=2)
ax2.set_xlabel(r'$(V_{b}/W)_{max}$ [-]', fontdict={'fontsize': 9, 'fontname': 'serif', 'fontweight': 'bold'})
ax2.set_ylabel('Annual frequency \n of exceedance', fontdict={'fontsize': 9, 'fontname': 'serif', 'fontweight': 'bold'})
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_xlim([x2_min, x2_max])
ax2.set_xticks(log_ticks_sparse(x2_min, x2_max, max_labels=4))
ax2.get_xaxis().set_major_formatter(mticker.LogFormatterMathtext())
ax2.set_yticks(ticks = [1e-6,1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
ax2.set_yticklabels(labels = ['$10^{-6}$','$10^{-5}$', '$10^{-4}$', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$'] , fontdict={'fontsize': 9, 'fontname': 'serif'})
ax2.set_ylim([1e-5,1e-1])
ax2.grid(visible = True, which='minor', axis = 'both', alpha = 0.15)
ax2.grid(visible = True, which='major', axis = 'both', alpha = 0.7)

lam_q, TR, TR_r = anotar_TR(ax2, Vb_W_th, Col_comparacion_2, valores_sumatoria_2,
                            redondeo_anos=10, color='tab:blue')

fig2.subplots_adjust(wspace=0.1, hspace=0.125, left=0.23, bottom=0.15, right=0.94, top=0.92)
fig2.savefig('Risk_curve_slab.svg', dpi=1000, facecolor='w', edgecolor='k',
        orientation='portrait',  format='svg',)
self.ui.Vb_W_Risk_CSS_Exceedance.canvas.draw()
self.ui.Vb_W_Risk_CSS_Exceedance.canvas.show()

sns.set_style('whitegrid')
plt.rcParams.update({
    "figure.figsize": (ancho/2.54, alto/2.54),  # cm → pulgadas
    "font.family": "serif",
    "font.size": 10
})

# Ahora trabajas directamente sobre el canvas de Qt
fig3 = self.ui.Vu_Vn_Risk_CSS_Exceedance.canvas.figure
fig3.clear()
ax3 = fig3.add_subplot(111)

sns.set_style('ticks')
ax3.plot(Col_comparacion_3, valores_sumatoria_3, color='black', linewidth=2)
ax3.set_xlabel(r'$(V_{u}/V_{n})_{max}$ [-]', fontdict={'fontsize': 9, 'fontname': 'serif', 'fontweight': 'bold'})
ax3.set_ylabel('Annual frequency \n of exceedance', fontdict={'fontsize': 9, 'fontname': 'serif', 'fontweight': 'bold'})
ax3.set_xscale('log')
ax3.set_yscale('log')
ax3.set_xlim([x3_min, x3_max])
ax3.set_xticks(log_ticks_sparse(x3_min, x3_max, max_labels=4))
ax3.get_xaxis().set_major_formatter(mticker.LogFormatterMathtext())
ax3.set_yticks(ticks = [1e-6,1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
ax3.set_yticklabels(labels = ['$10^{-6}$','$10^{-5}$', '$10^{-4}$', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$'] , fontdict={'fontsize': 9, 'fontname': 'serif'})
ax3.set_ylim([1e-5,1e-1])
ax3.grid(visible = True, which='minor', axis = 'both', alpha = 0.15)
ax3.grid(visible = True, which='major', axis = 'both', alpha = 0.7)
lam_q, TR, TR_r = anotar_TR(ax3, Vu_Vn_th, Col_comparacion_3, valores_sumatoria_3,
                            redondeo_anos=10, color='tab:blue')
fig3.subplots_adjust(wspace=0.1, hspace=0.125, left=0.23, bottom=0.15, right=0.94, top=0.92)
fig3.savefig('Risk_curve_slab.svg', dpi=1000, facecolor='w', edgecolor='k',
        orientation='portrait',  format='svg',)
self.ui.Vu_Vn_Risk_CSS_Exceedance.canvas.draw()
self.ui.Vu_Vn_Risk_CSS_Exceedance.canvas.show()


sns.set_style('whitegrid')
plt.rcParams.update({
    "figure.figsize": (ancho/2.54, alto/2.54),  # cm → pulgadas
    "font.family": "serif",
    "font.size": 10
})

# Ahora trabajas directamente sobre el canvas de Qt
fig4 = self.ui.PFAmax_CSS_Exceedance.canvas.figure
fig4.clear()
ax4 = fig4.add_subplot(111)

sns.set_style('ticks')
ax4.plot(Col_comparacion_4, valores_sumatoria_4, color='black', linewidth=2)
ax4.set_xlabel(r'$PFA_{max}$ [g]', fontdict={'fontsize': 9, 'fontname': 'serif', 'fontweight': 'bold'})
ax4.set_ylabel('Annual frequency \n of exceedance', fontdict={'fontsize': 9, 'fontname': 'serif', 'fontweight': 'bold'})
ax4.set_xscale('log')
ax4.set_yscale('log')
ax4.set_xlim([x4_min, x4_max])
ax4.set_xticks(log_ticks_sparse(x4_min, x4_max, max_labels=4))
ax4.get_xaxis().set_major_formatter(mticker.LogFormatterMathtext())
ax4.set_yticks(ticks = [1e-6,1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
ax4.set_yticklabels(labels = ['$10^{-6}$','$10^{-5}$', '$10^{-4}$', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$'] , fontdict={'fontsize': 9, 'fontname': 'serif'})
ax4.set_ylim([1e-5,1e-1])
ax4.grid(visible = True, which='minor', axis = 'both', alpha = 0.15)
ax4.grid(visible = True, which='major', axis = 'both', alpha = 0.7)
lam_q, TR, TR_r = anotar_TR(ax4, PFA_th, Col_comparacion_4, valores_sumatoria_4,
                            redondeo_anos=10, color='tab:blue')
fig4.subplots_adjust(wspace=0.1, hspace=0.125, left=0.23, bottom=0.15, right=0.94, top=0.92)
fig4.savefig('Risk_curve_slab.svg', dpi=1000, facecolor='w', edgecolor='k',
        orientation='portrait',  format='svg',)
self.ui.PFAmax_CSS_Exceedance.canvas.draw()
self.ui.PFAmax_CSS_Exceedance.canvas.show()

sns.set_style('whitegrid')
plt.rcParams.update({
    "figure.figsize": (ancho/2.54, alto/2.54),  # cm → pulgadas
    "font.family": "serif",
    "font.size": 10
})

# Ahora trabajas directamente sobre el canvas de Qt
fig5 = self.ui.Rot_Col_max_Risk_CSS_Exceedance.canvas.figure
fig5.clear()
ax5 = fig5.add_subplot(111)
sns.set_style('ticks')
ax5.plot(Col_comparacion_5, valores_sumatoria_5, color='black', linewidth=2)
ax5.set_xlabel(r'$\theta_{max}^{Col}$ [rad]', fontdict={'fontsize': 9, 'fontname': 'serif', 'fontweight': 'bold'})
ax5.set_ylabel('Annual frequency \n of exceedance', fontdict={'fontsize': 9, 'fontname': 'serif', 'fontweight': 'bold'})
ax5.set_xscale('log')
ax5.set_yscale('log')
ax5.set_xlim([x5_min, x5_max])
ax5.set_xticks(log_ticks_sparse(x5_min, x5_max, max_labels=4))
ax5.get_xaxis().set_major_formatter(mticker.LogFormatterMathtext())
ax5.set_yticks(ticks = [1e-6,1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
ax5.set_yticklabels(labels = ['$10^{-6}$','$10^{-5}$', '$10^{-4}$', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$'] , fontdict={'fontsize': 9, 'fontname': 'serif'})
ax5.set_ylim([1e-5,1e-1])
ax5.grid(visible = True, which='minor', axis = 'both', alpha = 0.15)
ax5.grid(visible = True, which='major', axis = 'both', alpha = 0.7)
lam_q, TR, TR_r = anotar_TR(ax5, Rot_Col_th, Col_comparacion_5, valores_sumatoria_5,
                            redondeo_anos=10, color='tab:blue')
fig5.subplots_adjust(wspace=0.1, hspace=0.125, left=0.23, bottom=0.15, right=0.94, top=0.92)
fig5.savefig('Risk_curve_slab.svg', dpi=1000, facecolor='w', edgecolor='k',
        orientation='portrait',  format='svg',)
self.ui.Rot_Col_max_Risk_CSS_Exceedance.canvas.draw()
self.ui.Rot_Col_max_Risk_CSS_Exceedance.canvas.show()

sns.set_style('whitegrid')
plt.rcParams.update({
    "figure.figsize": (ancho/2.54, alto/2.54),  # cm → pulgadas
    "font.family": "serif",
    "font.size": 10
})

# Ahora trabajas directamente sobre el canvas de Qt
fig6 = self.ui.Alpha_Risk_CSS_Exceedance.canvas.figure
fig6.clear()
ax6 = fig6.add_subplot(111)
sns.set_style('ticks')
ax6.plot(Col_comparacion_6, valores_sumatoria_6, color='black', linewidth=2)
ax6.set_xlabel(r'$\alpha_{max}$ [-]', fontdict={'fontsize': 9, 'fontname': 'serif', 'fontweight': 'bold'})
ax6.set_ylabel('Annual frequency \n of exceedance', fontdict={'fontsize': 9, 'fontname': 'serif', 'fontweight': 'bold'})
ax6.set_xscale('log')
ax6.set_yscale('log')
ax6.set_xlim([x6_min, x6_max])
ax6.set_xticks(log_ticks_sparse(x6_min, x6_max, max_labels=4))
ax6.get_xaxis().set_major_formatter(mticker.LogFormatterMathtext())
ax6.set_yticks(ticks = [1e-6,1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
ax6.set_yticklabels(labels = ['$10^{-6}$','$10^{-5}$', '$10^{-4}$', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$'] , fontdict={'fontsize': 9, 'fontname': 'serif'})
ax6.set_ylim([1e-5,1e-1])
ax6.grid(visible = True, which='minor', axis = 'both', alpha = 0.15)
ax6.grid(visible = True, which='major', axis = 'both', alpha = 0.7)
lam_q, TR, TR_r = anotar_TR(ax6, Alpha_th, Col_comparacion_6, valores_sumatoria_6,
                            redondeo_anos=10, color='tab:blue')
fig6.subplots_adjust(wspace=0.1, hspace=0.125, left=0.23, bottom=0.15, right=0.94, top=0.92)
fig6.savefig('Risk_curve_slab.svg', dpi=1000, facecolor='w', edgecolor='k',
        orientation='portrait',  format='svg',)
self.ui.Alpha_Risk_CSS_Exceedance.canvas.draw()
self.ui.Alpha_Risk_CSS_Exceedance.canvas.show()
