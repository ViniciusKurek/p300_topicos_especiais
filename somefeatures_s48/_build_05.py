"""Gera 05-viz_selection.ipynb."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
M("""## Visualização e seleção de características

Equivalente ao `05-viz_selection.ipynb` do SomeFeatures.

**Mudanças em relação ao tutorial:**
- O `plot_features` do tutorial ficou sem a etapa de organização dos dados. Aqui ela está **completa**. Como as classes têm tamanhos diferentes
  (1:5), não dá para montar um array `(features, classes, amostras, canais)` retangular, então usamos uma lista por classe.
- Com 32 canais escolhemos o par **Cz × Pz** (onde o P300 é máximo) e também fazemos o **PCA** sugerido no tutorial.
- **Desafio 1:** `VarianceThreshold`, `SelectKBest` (univariada) e `RFE`, mais a seleção **stepwise** usada pelo artigo (BCI2000 / `P300speller_predict_letter.py`).
- **Desafio 2:** scatter das características escolhidas por cada método e **comparação com um classificador**.
- **Separação treino/teste igual à do artigo:** a seleção e o treino usam só a **calibração** (`train`, 1.800 épocas) e a avaliação usa os runs de **teste** (5.040).
  Se a seleção usasse todos os dados, a avaliação ficaria otimista (*data leakage*).
- Comparamos os dois conjuntos do notebook 04: **tutorial** (288 = 32 × 9) e **temporal** (384 = 32 × 12)."""),
C("""import sys
sys.path.append('..')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, RFE
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import statsmodels.api as sm

y = np.load('data/s48_labels.npy')
meta = pd.read_csv('data/s48_metadata.csv')
sets = {
    'tutorial': (np.load('data/s48_features.npy'),
                 pd.read_csv('data/s48_features_names.csv', header=None)[0].values),
    'temporal': (np.load('data/s48_features_temporal.npy'),
                 pd.read_csv('data/s48_features_temporal_names.csv', header=None)[0].values),
}
tr = (meta['fase'] == 'train').values
te = (meta['fase'] == 'test').values
for k, (F, n) in sets.items():
    print(k, F.shape)
print('treino:', tr.sum(), '| teste:', te.sum())"""),
M("""### Visualização das características (`plot_features` completo)

Organização: `data[f][c]` = matriz `(amostras da classe c, canais)` da característica `f`. Para a nuvem *miss* não esconder a *hit*,
sorteamos o mesmo número de *miss* que de *hit*."""),
C("""plt.rcParams['figure.figsize'] = (6, 5)
ch_names = [c.split('_')[0] for c in sets['tutorial'][1][::9]]

def organizar(F, cols, feat_names, y, rng=np.random.default_rng(0)):
    '''(amostras, canais*feat) -> data[f][classe] = (amostras, canais)'''
    idx_hit = np.where(y == 1)[0]
    idx_miss = rng.choice(np.where(y == 0)[0], len(idx_hit), replace=False)
    data = []
    for fn in feat_names:
        sel = [i for i, c in enumerate(cols) if c.endswith('_' + fn)]
        data.append([F[idx_miss][:, sel], F[idx_hit][:, sel]])
    return data

def plot_features(features, features_names, classes_names, ch_1, ch_2, ncols=4):
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows))
    for ax, feature, fname in zip(np.ravel(axes), features, features_names):
        for cl, marker in zip(range(len(classes_names)), ('P', 'X')):
            ax.scatter(feature[cl][:, ch_1], feature[cl][:, ch_2], marker=marker, s=10, alpha=.4)
        ax.legend(classes_names, fontsize=8); ax.set_title(f'Característica: {fname}')
        ax.set_xlabel(ch_names[ch_1]); ax.set_ylabel(ch_names[ch_2])
    for ax in np.ravel(axes)[len(features):]: ax.axis('off')
    plt.tight_layout(); plt.show()

feat_tut = ['WAMP', 'VAR', 'RMS', 'WL', 'ZC', 'FMD', 'FMN', 'MMDF', 'MMNF']
data = organizar(*sets['tutorial'], feat_tut, y)
cz, pz = ch_names.index('Cz'), ch_names.index('Pz')
plot_features(data, feat_tut, ('miss', 'hit'), cz, pz)"""),
M("""As nuvens *hit* e *miss* se sobrepõem quase totalmente em todas as características do tutorial: nenhuma delas, sozinha e em Cz × Pz, separa as classes.

O mesmo gráfico para a amplitude média nas janelas próximas do pico do P300 (notebook 03):"""),
C("""feat_tmp = ['257ms', '304ms', '351ms', '398ms', '445ms', '492ms']
data_t = organizar(*sets['temporal'], feat_tmp, y)
plot_features(data_t, [f'amplitude média em {f}' for f in feat_tmp], ('miss', 'hit'), cz, pz, ncols=3)"""),
M("""Aqui aparece um **deslocamento** da nuvem *hit* para valores positivos em ~400–450 ms: é o P300. Mas a sobreposição continua grande,
porque uma época isolada tem relação sinal-ruído baixa (como visto no notebook 03).

#### PCA (sugestão do tutorial para muitos canais)
Projetamos todas as colunas de cada conjunto (padronizadas) em 2 componentes."""),
C("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (k, (F, _)) in zip(axes, sets.items()):
    Z = PCA(2).fit(StandardScaler().fit_transform(F[tr])).transform(StandardScaler().fit(F[tr]).transform(F))
    for cl, mk, nome in [(0, 'P', 'miss'), (1, 'X', 'hit')]:
        ax.scatter(Z[y == cl, 0], Z[y == cl, 1], s=6, alpha=.3, marker=mk, label=nome)
    ax.set_title(f'PCA — conjunto {k}'); ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.legend()
plt.tight_layout(); plt.show()"""),
M("""O PCA não usa os rótulos: ele procura as direções de **maior variância**, e no EEG essas direções são dominadas por ruído de fundo e artefatos,
não pelo P300. Por isso as classes continuam misturadas. Isso motiva a **seleção supervisionada** a seguir.

## Seleção de características (Desafio 1)

Todos os métodos são ajustados **só na calibração**. Usamos K = 60 nos métodos em que é preciso escolher K, o mesmo número do artigo (*"the best 60 features"*)."""),
C("""K = 60
sel = {}      # sel[(conjunto, método)] = índices das colunas escolhidas

for k, (F, cols) in sets.items():
    Ftr, ytr = F[tr], y[tr]
    sc = StandardScaler().fit(Ftr); Ztr = sc.transform(Ftr)

    # 1) VarianceThreshold: depende da escala, então normalizamos em [0, 1] e removemos colunas com variância < 0.01
    vt = VarianceThreshold(0.01).fit(MinMaxScaler().fit_transform(Ftr))
    sel[(k, 'VarianceThreshold')] = np.where(vt.get_support())[0]

    # 2) Univariada: ANOVA F (equivalente a um teste t para 2 classes)
    skb = SelectKBest(f_classif, k=K).fit(Ztr, ytr)
    sel[(k, 'SelectKBest')] = np.argsort(-skb.scores_)[:K]

    # 3) RFE com LDA: remove 10 colunas por iteração, as de menor |peso|
    rfe = RFE(LDA(solver='lsqr', shrinkage='auto'), n_features_to_select=K, step=10).fit(Ztr, ytr)
    sel[(k, 'RFE')] = np.where(rfe.support_)[0]

for (k, m), idx in sel.items():
    print(f'{k:9s} {m:18s} {len(idx):4d} colunas')"""),
M("""**4) Stepwise do artigo.** Os autores treinaram SWLDA (*stepwise* LDA) no BCI2000. O `P300speller_predict_letter.py` do repositório faz uma versão
de eliminação para trás: ajusta uma regressão linear (OLS) com todas as colunas, remove a de maior p-valor até todas terem p ≤ 0,08,
e fica com as 60 de menor p-valor. Reproduzimos a mesma lógica (`get_stats` do repositório), com rótulos ±1 como no código original."""),
C("""def get_stats(dat, x_columns, y):
    return sm.OLS(y, dat[:, x_columns]).fit()

def stepwise_repo(F, y, penter=0.08, n_best=60):
    x_column = np.arange(F.shape[1])
    while True:
        res = get_stats(F, x_column, y)
        if np.max(res.pvalues) <= penter or len(x_column) <= n_best:
            break
        x_column = np.delete(x_column, np.argmax(res.pvalues))
    return x_column[np.argsort(res.pvalues)[:n_best]]

for k, (F, cols) in sets.items():
    Z = StandardScaler().fit(F[tr]).transform(F[tr])
    sel[(k, 'Stepwise (artigo)')] = stepwise_repo(sm.add_constant(Z)[:, 1:], np.where(y[tr] == 1, 1, -1))
    print(k, 'stepwise ->', len(sel[(k, 'Stepwise (artigo)')]), 'colunas')"""),
M("""#### Quais características cada método escolheu?

Para entender a seleção, contamos **de quais canais** e **de qual característica ou latência** vêm as colunas escolhidas."""),
C("""def resumo(k, m, top=8):
    cols = sets[k][1][sel[(k, m)]]
    ch = pd.Series([c.split('_')[0] for c in cols]).value_counts().head(top)
    ft = pd.Series([c.split('_')[1] for c in cols]).value_counts().head(top)
    return ', '.join(f'{a}({b})' for a, b in ch.items()), ', '.join(f'{a}({b})' for a, b in ft.items())

rows = []
for (k, m) in sel:
    c, f = resumo(k, m)
    rows.append({'conjunto': k, 'método': m, 'nº': len(sel[(k, m)]), 'canais mais escolhidos': c, 'característica/latência': f})
pd.set_option('display.max_colwidth', 120)
pd.DataFrame(rows)"""),
M("""### Desafio 2: scatter das características escolhidas

Para cada método, o scatter das **2 melhores colunas** (as de maior F-score entre as escolhidas, já que RFE e VarianceThreshold não ordenam)."""),
C("""fig, axes = plt.subplots(2, 4, figsize=(20, 9))
rng = np.random.default_rng(1)
for row, k in enumerate(sets):
    F, cols = sets[k]
    Z = StandardScaler().fit(F[tr]).transform(F)
    fscore = f_classif(Z[tr], y[tr])[0]
    for ax, m in zip(axes[row], ['VarianceThreshold', 'SelectKBest', 'RFE', 'Stepwise (artigo)']):
        idx = sel[(k, m)]
        a, b = idx[np.argsort(-fscore[idx])[:2]]
        hi = np.where(y == 1)[0]; mi = rng.choice(np.where(y == 0)[0], len(hi), replace=False)
        ax.scatter(Z[mi, a], Z[mi, b], s=6, alpha=.3, marker='P', label='miss')
        ax.scatter(Z[hi, a], Z[hi, b], s=6, alpha=.3, marker='X', label='hit')
        ax.set_xlabel(cols[a]); ax.set_ylabel(cols[b]); ax.set_title(f'{k} — {m}', fontsize=10); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()"""),
M("""## Validação com classificador

Como o tutorial propõe, comparamos as escolhas visuais com um classificador. Usamos **LDA com *shrinkage***, o equivalente moderno do
SWLDA do artigo (*shrinkage* regulariza a covariância, o que é importante com centenas de colunas e só 1.800 épocas de treino).

Métricas sobre o **teste** (épocas isoladas, desbalanceadas 1:5):
- **acurácia balanceada**: a acurácia simples daria 83% para um classificador que sempre responde "miss";
- **AUC**: probabilidade de uma época *hit* receber pontuação maior que uma *miss* (0,5 = acaso)."""),
C("""res, scores = [], {}
for k, (F, cols) in sets.items():
    sc = StandardScaler().fit(F[tr]); Z = sc.transform(F)
    for m in ['todas', 'VarianceThreshold', 'SelectKBest', 'RFE', 'Stepwise (artigo)']:
        idx = np.arange(F.shape[1]) if m == 'todas' else sel[(k, m)]
        clf = LDA(solver='lsqr', shrinkage='auto').fit(Z[tr][:, idx], y[tr])
        s = clf.decision_function(Z[te][:, idx])
        res.append({'conjunto': k, 'seleção': m, 'nº col.': len(idx),
                    'acurácia balanceada': balanced_accuracy_score(y[te], clf.predict(Z[te][:, idx])),
                    'AUC': roc_auc_score(y[te], s)})
        scores[(k, m)] = s
tab = pd.DataFrame(res).round(3)
tab"""),
M("""### Do classificador à letra: acurácia do speller

A métrica que importa num speller é **acertar a letra**. Seguindo o artigo e o repositório (`detect_letter_P3speller`), para cada letra somamos as
pontuações do classificador de cada linha/coluna ao longo de *n* repetições. A linha e a coluna com maior soma definem a letra prevista.
Cada palavra de teste tem 7 letras × 15 repetições × 12 flashes = 1.260 épocas, e as épocas estão em ordem cronológica, como a função espera."""),
C("""spellermatrix = ['A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R',
                 'S','T','U','V','W','X','Y','Z','1','2','3','4','5','6','7','8','9','_']
params = {'seq_code': range(1, 13), 'full_repeat': 15, 'spellermatrix': spellermatrix}
meta_te = meta[te].reset_index(drop=True)

# Mesma lógica de functions/func_preproc.detect_letter_P3speller. A função original usa np.chararray,
# que foi removido no NumPy 2.x; aqui a resposta é guardada numa lista de caracteres.
def detect_letter_P3speller(pred_score, word_len, label, letter_ind, markers_seq, params):
    n_seq = len(params['seq_code'])
    correct = np.zeros(params['full_repeat'])
    for n_repeat in range(params['full_repeat']):
        answer = []
        for n_letter in range(word_len):
            begin = n_seq * params['full_repeat'] * n_letter
            end = begin + (n_repeat + 1) * n_seq
            code = np.zeros(n_seq)
            for j in range(begin, end):
                code[int(markers_seq[letter_ind[j]]) - 1] += pred_score[j]
            row, col = np.argmax(code[:6]), np.argmax(code[6:12])
            answer.append(params['spellermatrix'][row * 6 + col])
        text = ''.join(answer)
        correct[n_repeat] = sum(a == b for a, b in zip(text, label))
    return {'text_result': text, 'correct_on_repetition': correct,
            'acc_on_repetition': correct / len(label)}

def acc_speller(s):
    acc = np.zeros(15); txt = []
    for run in sorted(meta_te['run'].unique()):
        mk = (meta_te['run'] == run).values
        word = meta_te.loc[mk, 'palavra'].iloc[0]
        out = detect_letter_P3speller(s[mk], len(word), word, np.arange(mk.sum()),
                                      meta_te.loc[mk, 'seq_code'].values, params)
        acc += out['correct_on_repetition']; txt.append(f"{word}->{out['text_result']}")
    return acc / len(meta_te['palavra'].unique()) / 7, txt

plt.figure(figsize=(10, 5))
for (k, m), s in scores.items():
    if m in ('todas', 'SelectKBest', 'Stepwise (artigo)'):
        a, txt = acc_speller(s)
        plt.plot(range(1, 16), a * 100, marker='o', ls='-' if k == 'temporal' else '--', label=f'{k} — {m}')
        print(f'{k:9s} {m:18s} 15 rep: {a[-1]*100:5.1f}%   {txt}')
plt.axhline(100/36, color='gray', ls=':', label='acaso (1/36)')
plt.xlabel('nº de repetições'); plt.ylabel('acurácia de letras (%)'); plt.ylim(0, 105)
plt.grid(alpha=.4); plt.legend(fontsize=8); plt.title('Participante 48 — acurácia do speller (28 letras de teste)'); plt.show()"""),
M("""## Discussão (participante 48)

| conjunto | melhor AUC (época) | acurácia de letras, 15 rep. |
|---|---|---|
| tutorial (EMG) | ≈ 0,55 (quase acaso) | ≈ 11–18% (acaso = 2,8%) |
| temporal (repositório) | **0,85** (todas as 384) | **100%** (todas), 96,4% (60 selecionadas) |

- **As características do tutorial (energia e espectro, vindas do EMG) não servem para P300.** O classificador fica perto do acaso por época, e o speller
  erra quase todas as letras. O P300 é uma deflexão de poucos µV com **latência fixa**: muda a *forma* da onda, mas quase não muda a energia total
  nem a frequência dominante de uma janela de 600 ms. Na janela de 1–10 Hz sobram só cerca de 6 bins de frequência, o que também limita FMD, FMN, MMDF e MMNF.
- **A amplitude média por janela (repositório do artigo) é a característica adequada.** Com ela o speller acerta as 28 letras de teste com 15 repetições.
- **O que cada seletor escolheu (conjunto temporal):** `SelectKBest` concentrou-se em 445–492 ms e `Stepwise` em ~400 ms, as latências do P300 no notebook 03,
  em canais centrais e parietais (Cz, FC1, CP1). Mas também entram FP2, AF4 e F8: o componente ocular pós-alvo. `RFE` espalhou as escolhas por canais occipitais (O1, O2, P8),
  porque, sendo multivariado, ele escolhe colunas que se *complementam* e não as melhores individualmente.
- **Selecionar não melhorou o resultado aqui:** o LDA com *shrinkage* e todas as colunas teve a maior AUC. A regularização já faz uma espécie de "seleção suave",
  e cortar para 60 colunas perde informação (`SelectKBest` foi o pior: ele escolhe colunas redundantes, vizinhas no tempo e no espaço). Entre os métodos com 60 colunas,
  **RFE (0,843) quase igualou o conjunto completo**. A seleção continua útil para interpretar o modelo e reduzir custo, e para classificadores sem regularização.
- **`VarianceThreshold`** é não supervisionado: só remove colunas quase constantes. No conjunto tutorial removeu pouco (288 → 268). No temporal removeu 242 colunas
  e piorou a AUC (0,847 → 0,812), porque variância baixa **não** significa ausência de informação discriminativa.
- **Época isolada × letra:** com AUC de 0,85 por época, somar as pontuações de 15 repetições leva a 100% das letras. É o mesmo princípio de calcular a média do notebook 03.
- Os números valem para **um participante**. O artigo mostra grande variação entre os 55 participantes."""),
]
nb['cells'] = cells
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '05-viz_selection.ipynb')
