"""Gera 03_visualization.ipynb."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
M("""### Visualização de dados para identificação e comparação de eventos

Equivalente ao `03_visualization.ipynb` do SomeFeatures: comparar a **média** das épocas *hit* (alvo) e *miss* (não-alvo).

**Mudanças em relação ao tutorial:**
- O tutorial carregava `s08-epo.fif` (sem o filtro do notebook 02). Lá isso não importava, porque os dados já vinham filtrados.
  Aqui carregamos **`s48_filtered-epo.fif`**: sem filtro, a deriva lenta domina a média.
- Com 32 canais, plotamos *hit* e *miss* **no mesmo eixo**, em vez de duas figuras separadas, o que facilita a comparação.
- Acrescentamos o que o artigo e o repositório fazem: a **média de Fz, Cz e Pz** (`P300speller_visualization_ERP.py`), a latência do pico
  e **mapas topográficos** (montagem `biosemi32`), que só são possíveis porque temos as posições dos 32 eletrodos.
- Fazemos os exercícios propostos no tutorial: média de todos os eletrodos e épocas únicas."""),
C("""import mne
import numpy as np
import matplotlib.pyplot as plt

epochs = mne.read_epochs('data/s48_filtered-epo.fif', verbose=False)
epochs.set_montage(mne.channels.make_standard_montage('biosemi32'), match_case=False)

# O artigo calcula os ERPs do speller só com os runs de teste
# (a calibração não teve feedback visual). Deixamos as duas opções:
usar = 'test'          # 'test' (como o artigo) ou 'all'
ep = epochs[f'fase == "{usar}"'] if usar != 'all' else epochs
hit, miss = ep['hit'].average(), ep['miss'].average()
print(ep)"""),
C("""def plots_evoked(ev_hit, ev_miss):
    '''plots_evoked do tutorial para 32 canais, com hit (azul) e miss (vermelho) sobrepostos.'''
    t = ev_hit.times
    fig, axes = plt.subplots(nrows=8, ncols=4, figsize=(16, 18), sharex=True, sharey=True)
    for i, (ax, ch) in enumerate(zip(axes.flatten(), ev_hit.ch_names)):
        ax.plot(t, ev_hit.data[i] * 1e6, color='blue', label='hit')
        ax.plot(t, ev_miss.data[i] * 1e6, color='red', label='miss')
        ax.set_title(f'Canal: {ch}', fontsize=9)
        ax.axvline(0, color='k', lw=.8); ax.grid(True, linestyle='--', alpha=0.5)
    axes[0, 0].legend()
    fig.supxlabel('Tempo (s)'); fig.supylabel('Amplitude (µV)')
    plt.tight_layout(); plt.show()

plots_evoked(hit, miss)"""),
M("""**Leitura (participante 48, runs de teste):**
- Nos canais centro-parietais e occipitais (Cz, CP1, CP2, Pz, P3, PO3, O1) a média *hit* mostra uma **positividade de cerca de 2 µV entre 250 e 450 ms**: é o P300.
  Logo depois vem uma negatividade em cerca de 600 ms. A amplitude deste participante é pequena.
- A média *miss* fica quase plana, com uma oscilação periódica: é a resposta ao piscar a cada 187,5 ms. Na média de centenas de épocas,
  a atividade que não está travada no estímulo se cancela.
- **Atenção a FP1, FP2, AF3, AF4 e F8:** há uma deflexão grande (cerca de 8 µV) em torno de 600 ms *apenas no hit*. A topografia é frontal-polar,
  o que é típico de **artefato ocular** (piscada ou movimento dos olhos depois de reconhecer o alvo). Ou seja, não é P300, mas é informação
  que discrimina as classes. Vale lembrar disso na seleção de características (notebook 05): se as melhores características forem de FP1/FP2,
  o classificador pode estar aprendendo o olho, e não o cérebro.

#### Linha média (Fz, Cz, Pz) — como no repositório e na Fig. 5 do artigo"""),
C("""mid = ['FZ', 'Cz', 'Pz']
t_ms = hit.times * 1000
h_mid = hit.copy().pick(mid).data.mean(0) * 1e6
m_mid = miss.copy().pick(mid).data.mean(0) * 1e6

i_pk = np.argmax(np.where((t_ms > 150) & (t_ms < 600), h_mid, -np.inf))
plt.figure(figsize=(10, 4))
plt.plot(t_ms, h_mid, color=[1, .5, 0], label='target (hit)')
plt.plot(t_ms, m_mid, color='k', label='non-target (miss)')
plt.axvline(t_ms[i_pk], ls='--', color='gray')
plt.title(f'Média de Fz/Cz/Pz — pico em {t_ms[i_pk]:.0f} ms ({h_mid[i_pk]:.1f} µV)')
plt.xlabel('ms'); plt.ylabel('µV'); plt.grid(alpha=.4); plt.legend(); plt.xlim(-200, 1000); plt.show()"""),
M("""Aparecem dois picos positivos: **cerca de 280 ms** (perto dos 262 ms que o artigo relata na média de todos os participantes) e o maior, em **cerca de 420 ms**.
Variações de latência e de forma entre participantes são normais. Um P300 "tardio" com componentes múltiplos é comum em spellers.

#### Mapas topográficos

A diferença *hit − miss* mostra **onde** no escalpo o efeito acontece. O P300 clássico (P3b) fica máximo na região centro-parietal."""),
C("""diff = mne.combine_evoked([hit, miss], weights=[1, -1])
diff.plot_topomap(times=[0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6], ch_type='eeg', units='µV', scalings=1e6,
                  time_unit='ms', show=True);"""),
M("""Em 300–400 ms a positividade é **centro-parietal** (P300). Em 400 ms (negativo) e 600 ms (positivo) o efeito fica concentrado nos **eletrodos frontais-polares**,
o que confirma o componente ocular comentado acima."""),
C("""diff.plot_joint(times='peaks', title='hit − miss (todos os canais + topografia nos picos)');"""),
M("""#### Continuação da atividade (exercícios do tutorial)

**1) Média de todos os eletrodos**"""),
C("""plt.figure(figsize=(10, 4))
plt.plot(t_ms, hit.data.mean(0) * 1e6, 'b', label='hit')
plt.plot(t_ms, miss.data.mean(0) * 1e6, 'r', label='miss')
plt.title('Média de todos os 32 eletrodos'); plt.xlabel('ms'); plt.ylabel('µV')
plt.axvline(0, color='k', lw=.8); plt.grid(alpha=.4); plt.legend(); plt.show()"""),
M("""Calcular a média de todos os eletrodos **dilui** o P300: os frontais e occipitais têm polaridade ou latência diferentes. Por isso o artigo usa só a linha média.

**2) Épocas únicas de *hit* e *miss*** (em Cz), comparadas com a média:"""),
C("""rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
for ax, cls, cor, ev in zip(axes, ['hit', 'miss'], ['b', 'r'], [hit, miss]):
    d = ep[cls].get_data(picks='Cz')[:, 0] * 1e6
    for k in rng.choice(len(d), 5, replace=False):
        ax.plot(t_ms, d[k], color=cor, alpha=.3)
    ax.plot(t_ms, ev.copy().pick('Cz').data[0] * 1e6, color='k', lw=2, label='média')
    ax.set_title(f'Cz — 5 épocas {cls} isoladas'); ax.set_xlabel('ms'); ax.grid(alpha=.4); ax.legend()
axes[0].set_ylabel('µV'); plt.tight_layout(); plt.show()"""),
M("""Numa época isolada o ruído é da mesma ordem do P300, ou maior. É por isso que o speller **repete** cada linha e coluna
(até 15 vezes) e soma as pontuações. E é também por isso que a classificação de uma época isolada (notebooks 04 e 05) é difícil.

Uma forma de ver todas as épocas ao mesmo tempo é a *imagem de épocas*: cada linha é uma época e a cor é a amplitude."""),
C("""ep.plot_image(picks='Cz', group_by=None, combine=None, evoked=True, title='Cz — todas as épocas', show=True);"""),
M("""**3) Extra: calibração (`train`) × teste (`test`).** A calibração não tinha feedback visual. Existe diferença no ERP?"""),
C("""plt.figure(figsize=(10, 4))
for fase, cor in [('train', 'tab:green'), ('test', 'tab:orange')]:
    e = epochs[f'fase == "{fase}"']
    plt.plot(t_ms, e['hit'].average().pick(mid).data.mean(0) * 1e6, color=cor, label=f'hit — {fase}')
    plt.plot(t_ms, e['miss'].average().pick(mid).data.mean(0) * 1e6, color=cor, ls=':', label=f'miss — {fase}')
plt.title('Fz/Cz/Pz: calibração × teste'); plt.xlabel('ms'); plt.ylabel('µV')
plt.grid(alpha=.4); plt.legend(); plt.show()"""),
M("""Os ERPs de calibração e de teste são **praticamente idênticos**: a resposta do participante é estável ao longo da sessão.
Isso justifica usar as épocas de calibração para treinar e as de teste para avaliar, como no artigo."""),
]
nb['cells'] = cells
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '03_visualization.ipynb')
