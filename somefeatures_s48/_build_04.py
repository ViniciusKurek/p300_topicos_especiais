"""Gera 04-features.ipynb."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
M("""## Extração de características

Equivalente ao `04-features.ipynb` do SomeFeatures. Mantemos a mesma ideia: funções de características no domínio do **tempo**
e da **frequência**, aplicadas a cada canal de cada época, e depois montamos o vetor `(amostras, canais × características)`.

**Mudanças em relação ao tutorial (justificadas ao longo do notebook):**
1. **Janela de análise de 0–600 ms**, em vez da época inteira. A janela pré-estímulo (−200 a 0 ms) só serve para a baseline e não tem informação da resposta.
   600 ms é a janela que o artigo usa no classificador.
2. **Correções nas fórmulas do tutorial**: o denominador de VAR e RMS, o uso da FFT de um lado só, e FMD/MMDF como *frequências* (definição de Phinyomark et al.).
3. **Desafio 2**: implementação de todas as características listadas (WAMP, VAR, RMS, WL, ZC, FMD, FMN, MMDF, MMNF).
4. **Característica própria de P300**, vinda do repositório do artigo: amplitude média em janelas de tempo (`decimation_by_avg`).
   As características do tutorial vêm da literatura de EMG e medem *energia* e *conteúdo espectral*. Já o P300 é uma deflexão com
   **forma de onda e latência** fixas, e a amplitude ao longo do tempo é o que o discrimina (Krusienski et al., 2006)."""),
C("""import sys
sys.path.append('..')
from functions.func_preproc import decimation_by_avg

import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

epochs = mne.read_epochs('data/s48_filtered-epo.fif', verbose=False)
ep = epochs.copy().crop(tmin=0.0, tmax=0.6, include_tmax=False)   # janela de 0–600 ms
X = ep.get_data() * 1e6          # µV — evita números ~1e-12 nas potências
y = ep.events[:, 2]
fs = ep.info['sfreq']
ch_names = ep.ch_names
print('X:', X.shape, '| hit:', (y == 1).sum(), 'miss:', (y == 0).sum())"""),
M("""Uma característica é uma propriedade mensurável do fenômeno observado. As fórmulas abaixo vêm de *EMG Feature Extraction
for Tolerance of White Gaussian Noise* (Phinyomark et al.), a mesma referência do tutorial. $x_i$ é a amostra $i$ de uma época de um canal ($N$ amostras),
$P_j$ é a PSD e $A_j$ a amplitude do espectro no bin $j$ ($M$ bins), e $f_j$ é a frequência do bin.

### Domínio do tempo
| | Fórmula | Observação |
|---|---|---|
| WAMP | $\\sum_{i=1}^{N-1} [\\,|x_i-x_{i+1}| > th\\,]$ | quantidade de variações bruscas |
| VAR | $\\frac{1}{N-1}\\sum x_i^2$ | o tutorial dividia por `np.prod(x.shape)-1`, ou seja, pelo tamanho **do array inteiro** (todas as épocas e canais), e não por $N$ |
| RMS | $\\sqrt{\\frac{1}{N}\\sum x_i^2}$ | mesma correção |
| WL | $\\sum |x_{i+1}-x_i|$ | comprimento da forma de onda |
| ZC | $\\sum [\\,x_i x_{i+1} \\le 0\\,]$ | cruzamentos por zero (o sinal tem média ≈ 0 depois da baseline e do passa-alta) |

### Domínio da frequência (FFT de um lado só, `rfft`, porque o sinal é real e o espectro é simétrico)
| | Definição | Observação |
|---|---|---|
| FMD | $f$ tal que $\\sum_{j\\le FMD} P_j = \\frac12 \\sum_j P_j$ | o tutorial retornava $\\frac12\\sum P_j$, que é *metade da potência total* e não uma frequência |
| FMN | $\\sum f_j P_j / \\sum P_j$ | frequência média |
| MMDF | igual ao FMD, mas com $A_j$ no lugar de $P_j$ | mesma correção |
| MMNF | $\\sum f_j A_j / \\sum A_j$ | |"""),
C("""# ---------- domínio do tempo ----------
def wamp(x, th):
    return np.sum(np.abs(np.diff(x, axis=-1)) > th, axis=-1)

def var(x):
    return np.sum(x ** 2, axis=-1) / (x.shape[-1] - 1)

def rms(x):
    return np.sqrt(np.mean(np.abs(x) ** 2, axis=-1))

def wl(x):
    return np.sum(np.abs(np.diff(x, axis=-1)), axis=-1)

def zc(x):
    return np.sum(x[..., :-1] * x[..., 1:] <= 0, axis=-1)

# ---------- domínio da frequência ----------
def espectro(x, fs, fmax=15.0):
    A = np.abs(np.fft.rfft(x, axis=-1))
    f = np.fft.rfftfreq(x.shape[-1], d=1 / fs)
    keep = f <= fmax                      # descarta a banda já eliminada pelo filtro
    return f[keep], A[..., keep], A[..., keep] ** 2

def _mediana(f, S):
    c = np.cumsum(S, axis=-1)
    idx = np.argmax(c >= c[..., -1:] / 2, axis=-1)
    return f[idx]

def fmd(f, P):  return _mediana(f, P)
def mmdf(f, A): return _mediana(f, A)
def fmn(f, P):  return np.sum(f * P, axis=-1) / np.sum(P, axis=-1)
def mmnf(f, A): return np.sum(f * A, axis=-1) / np.sum(A, axis=-1)"""),
M("""**Limiar do WAMP:** não existe um valor universal (no EMG é tipicamente 10–50 mV). Usamos a mediana de $|x_i - x_{i+1}|$ em todos os dados,
assim a contagem fica longe de 0 e do máximo. É um critério simples, que pode ser explorado na seleção.

**Resolução espectral:** com 600 ms, os bins da FFT ficam a cada $1/0{,}6 \\approx 1{,}7$ Hz. Como o sinal foi filtrado em 1–10 Hz, sobram
poucos bins úteis (cerca de 6).

**Faixa do espectro (`fmax = 15 Hz`):** numa primeira versão usamos o espectro inteiro (0–256 Hz). O MMNF deu cerca de 22 Hz, uma frequência que o filtro
já tinha eliminado. O motivo: centenas de bins com amplitude residual pequena, mas não nula, "puxam" as médias ponderadas por $A_j$.
Por isso calculamos as características de frequência só até 15 Hz (a banda do filtro mais uma margem). Por isso esperamos que as características de frequência discriminem pouco. É uma limitação do método para ERPs e um ponto de discussão."""),
C("""th = np.median(np.abs(np.diff(X, axis=-1)))
print(f'Limiar WAMP: {th:.3f} µV')

f, A, P = espectro(X, fs)
print('Bins de frequência até 12 Hz:', np.round(f[f <= 12], 2))

feats = {
    'WAMP': wamp(X, th), 'VAR': var(X), 'RMS': rms(X), 'WL': wl(X), 'ZC': zc(X),
    'FMD': fmd(f, P), 'FMN': fmn(f, P), 'MMDF': mmdf(f, A), 'MMNF': mmnf(f, A),
}
for k, v in feats.items():
    print(f'{k:5s} {v.shape}  média hit={v[y==1].mean():9.3f}  miss={v[y==0].mean():9.3f}')"""),
M("""### Vetor de características (igual ao tutorial)

As características ficam com formato `(n_features, épocas, canais)`. Transpomos para `(épocas, canais, n_features)` e achatamos para
`(épocas, canais × n_features)`. A ordem das colunas fica `ch1_f1, ch1_f2, …, ch1_fK, ch2_f1, …`, como na tabela do tutorial."""),
C("""names = list(feats.keys())
final = np.array([feats[k] for k in names], dtype=float)        # (n_feat, épocas, canais)
X_ord = final.transpose(1, 2, 0)
X_final = X_ord.reshape(X_ord.shape[0], -1)
col_names = [f'{ch}_{fn}' for ch in ch_names for fn in names]
print('shape para classificação:', X_ord.shape)
print('shape para visualização:', X_final.shape)
print(col_names[:10], '...')"""),
M("""### Característica própria de P300: amplitude média por janela (repositório do artigo)

`decimation_by_avg` (de `functions/func_preproc.py`) substitui cada bloco de 24 amostras pela sua média.
Em 512 Hz isso equivale a ~21 Hz, e cada janela de 0–600 ms (307 amostras) vira **12 pontos de cerca de 47 ms**. Com 32 canais são **384 características**,
exatamente o vetor que o artigo usa para treinar o classificador (`[1800 × 384]`). Essa média funciona como passa-baixa e reduz o
ruído, mantendo a forma de onda do ERP."""),
C("""dec = decimation_by_avg(X.transpose(1, 2, 0), 24)        # função espera [ch x tempo x trial]
X_temp = dec.transpose(2, 0, 1)                          # (épocas, canais, 12)
t_centros = (np.arange(X_temp.shape[-1]) * 24 + 12) / fs * 1000
X_temp_final = X_temp.reshape(len(X_temp), -1)
col_temp = [f'{ch}_{int(t)}ms' for ch in ch_names for t in t_centros]
print(X_temp.shape, '->', X_temp_final.shape)"""),
M("""### Uma primeira olhada: quanto cada característica separa as classes?

Antes da seleção formal (notebook 05), calculamos para cada coluna o **tamanho de efeito d de Cohen** entre *hit* e *miss*
($d = (\\mu_{hit}-\\mu_{miss})/s_{pooled}$). Valores com $|d|$ perto de 0 indicam que a característica não discrimina, e acima de cerca de 0,5 indicam efeito médio."""),
C("""def cohen_d(F, y):
    a, b = F[y == 1], F[y == 0]
    s = np.sqrt(((len(a)-1)*a.var(0, ddof=1) + (len(b)-1)*b.var(0, ddof=1)) / (len(a)+len(b)-2))
    return (a.mean(0) - b.mean(0)) / (s + 1e-12)

d_tut = cohen_d(X_final, y).reshape(len(ch_names), len(names))
d_tmp = cohen_d(X_temp_final, y).reshape(len(ch_names), len(t_centros))

fig, axes = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw={'width_ratios': [len(names), len(t_centros)]})
for ax, d, xt, tit in [(axes[0], d_tut, names, 'Características do tutorial'),
                       (axes[1], d_tmp, [f'{int(t)}' for t in t_centros], 'Amplitude média por janela (ms)')]:
    im = ax.imshow(d, cmap='RdBu_r', vmin=-0.8, vmax=0.8, aspect='auto')
    ax.set_xticks(range(len(xt))); ax.set_xticklabels(xt, rotation=90)
    ax.set_yticks(range(len(ch_names))); ax.set_yticklabels(ch_names); ax.set_title(tit)
fig.colorbar(im, ax=axes, label="d de Cohen (hit − miss)")
plt.show()

for nome, F, cols in [('tutorial', X_final, col_names), ('temporal', X_temp_final, col_temp)]:
    d = cohen_d(F, y); o = np.argsort(-np.abs(d))[:8]
    print(f'Top-8 |d| ({nome}):', ', '.join(f'{cols[i]}={d[i]:+.2f}' for i in o))"""),
M("""**Como ler:** as características do tutorial (energia e espectro) tendem a ter efeitos pequenos, porque o P300 muda a **forma** da onda mais do que
a sua energia total ou a frequência dominante. Já as amplitudes por janela mostram efeitos mais claros nos canais e nas latências do P300 vistos
no notebook 03 (centro-parietais em ~250–450 ms). Também aparecem os frontais-polares (FP1/FP2) perto do fim da janela, que é o componente ocular.
A comparação objetiva entre os dois conjuntos fica para a seleção de características e a classificação (notebook 05).

### Gravação
Salvamos os dois conjuntos (e os nomes das colunas) separadamente, junto com os rótulos e o metadata (fase, run, palavra e código da linha/coluna).
O metadata é necessário no notebook 05 para separar treino e teste como no artigo, e para reconstruir as letras soletradas."""),
C("""np.save('data/s48_features.npy', X_final)
np.save('data/s48_features_temporal.npy', X_temp_final)
np.save('data/s48_labels.npy', y)
pd.Series(col_names).to_csv('data/s48_features_names.csv', index=False, header=False)
pd.Series(col_temp).to_csv('data/s48_features_temporal_names.csv', index=False, header=False)
ep.metadata.to_csv('data/s48_metadata.csv', index=False)
print(X_final.shape, X_temp_final.shape, y.shape)"""),
]
nb['cells'] = cells
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '04-features.ipynb')
