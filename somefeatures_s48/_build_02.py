"""Gera 02_preprocessing.ipynb."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
M("""### Pré-processamento dos dados (filtragem temporal)

Equivalente ao `02_preprocessing.ipynb` do SomeFeatures.

**Diferença fundamental:** no tutorial os dados *já vinham filtrados* (0.1–30 Hz + notch de 50 Hz), então o filtro era só
uma demonstração. O s48 está **cru**, então aqui o filtro é **parte necessária** do processamento.

**Escolha do filtro: passa-banda de 1–10 Hz**, justificado no artigo (*Technical Validation*):
- é *"uma das faixas convencionais para detecção de P300"*;
- o **passa-alta ≥ 1 Hz** remove a deriva lenta e o ruído não cerebral (movimento, suor);
- o **passa-baixa ≤ 10 Hz** remove a resposta SSVEP induzida pelo piscar contínuo da matriz do speller
  (um flash a cada 187,5 ms ≈ 5,3 Hz, mais os harmônicos) e também a rede elétrica (60 Hz). Por isso não precisamos de notch;
- os autores observaram que *"passa-baixa com corte mais alto não fez diferença"*.

> Para o **classificador** o artigo usou 0.5–10 Hz (menos ruído no speller). Isso pode ser feito no notebook 05 com o parâmetro `l_freq` abaixo.

**Implementação:** usamos a função do próprio repositório, `functions.func_filters.butter_bandpass_filter`
(Butterworth de ordem 4, fase zero com `sosfiltfilt`, igual ao `filtfilt` usado no MATLAB pelos autores).
Diferente do tutorial, que filtrava as **épocas** (`epochs.filter`), aqui filtramos o **sinal contínuo de cada run** e só depois
cortamos as épocas. Um filtro de 1 Hz tem resposta de vários segundos, e aplicá-lo em janelas de 1,2 s distorce as bordas."""),
C("""import sys
sys.path.append('..')            # para importar a pasta functions/ do repositório
from functions.func_filters import butter_bandpass_filter

import numpy as np
import mne
import pandas as pd
import matplotlib.pyplot as plt

l_freq, h_freq, order = 1.0, 10.0, 4
runs = ['train0', 'train1', 'test0', 'test1', 'test2', 'test3']

raws = [mne.io.read_raw_fif(f'data/s48_{r}-raw.fif', preload=True, verbose=False) for r in runs]
fs = raws[0].info['sfreq']"""),
C("""raws_filt = []
for raw in raws:
    data = raw.get_data()                                   # (canais x tempo), em V
    data_f = butter_bandpass_filter(data, l_freq, h_freq, fs, order)
    rf = mne.io.RawArray(data_f, raw.info.copy(), verbose=False)
    rf.set_annotations(raw.annotations)
    raws_filt.append(rf)"""),
M("""#### Efeito no espectro (PSD)

Antes de olhar as épocas, vale ver o efeito do filtro no domínio da frequência (o tutorial não faz isso, mas ajuda a justificar a faixa).
O que esperamos ver: no sinal cru, muita energia em < 1 Hz (deriva lenta) e o ruído de alta frequência; no filtrado, só a faixa de 1–10 Hz preservada."""),
C("""fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
raws[2].compute_psd(fmax=70, verbose=False).plot(axes=axes[0], show=False, average=True, amplitude=False)
raws_filt[2].compute_psd(fmax=70, verbose=False).plot(axes=axes[1], show=False, average=True, amplitude=False)
axes[0].set_title('Cru (run test0)'); axes[1].set_title(f'Filtrado {l_freq}-{h_freq} Hz')
for ax in axes:
    ax.axvspan(l_freq, h_freq, color='green', alpha=0.1)
plt.tight_layout(); plt.show()"""),
M("""**Leitura do gráfico:**
- No sinal cru, a maior potência está abaixo de 1 Hz (deriva) e há um vale em 57–63 Hz. Ou seja, **o sinal disponibilizado já tem um notch de 60 Hz**
  (rede elétrica da Coreia). Nem o artigo nem o README mencionam isso; o espectro é que revela.
- Não aparecem picos claros do piscar da matriz na média dos canais. Mesmo assim o corte em 10 Hz segue a recomendação do artigo.
- Depois do filtro, a banda de 1–10 Hz (verde) fica preservada, a potência abaixo de 1 Hz é atenuada e acima de 10 Hz cai mais de 40 dB."""),
M("""#### Épocas antes e depois

Repetimos a epocagem do notebook 01 (−200 a 1000 ms, baseline −200 a 0 ms) sobre o sinal filtrado."""),
C("""def epocar(raw_list):
    ep_list = []
    for raw, nome in zip(raw_list, runs):
        events, _ = mne.events_from_annotations(raw, event_id={'miss': 0, 'hit': 1}, verbose=False)
        ep = mne.Epochs(raw, events, {'miss': 0, 'hit': 1}, -0.2, 1.0, baseline=(-0.2, 0),
                        preload=True, verbose=False)
        ep_list.append(ep)
    return mne.concatenate_epochs(ep_list, verbose=False)

epochs = mne.read_epochs('data/s48-epo.fif', verbose=False)     # sem filtro (notebook 01)
epochs_filtradas = epocar(raws_filt)
epochs_filtradas.metadata = epochs.metadata.copy()              # mesma ordem de eventos
print(epochs.get_data().shape, epochs_filtradas.get_data().shape)"""),
C("""target = 'hit'
epo = 10

def plots_evoked(ep, color='red', titulo=''):
    '''Versão do plots_evoked do tutorial para 32 canais (grade 8x4), em µV.'''
    data = ep.get_data()[0] * 1e6
    t = ep.times
    fig, axes = plt.subplots(nrows=8, ncols=4, figsize=(16, 16), sharex=True)
    for i, (ax, ch) in enumerate(zip(axes.flatten(), ep.ch_names)):
        ax.plot(t, data[i], color=color)
        ax.set_title(f'Canal: {ch}', fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.axvline(0, color='k', lw=0.8)
    fig.supxlabel('Tempo (s)'); fig.supylabel('Amplitude (µV)'); fig.suptitle(titulo)
    plt.tight_layout(); plt.show()

plots_evoked(epochs[target][epo], 'red', f'Época {target} #{epo} — sem filtro')"""),
C("""plots_evoked(epochs_filtradas[target][epo], 'blue', f'Época {target} #{epo} — filtrada {l_freq}-{h_freq} Hz')"""),
M("""Sobreposição em Cz e Pz (a região onde o P300 é máximo) para comparar direto:"""),
C("""fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, ch in zip(axes, ['Cz', 'Pz']):
    ax.plot(epochs.times, epochs[target][epo].get_data(picks=ch)[0, 0] * 1e6, 'r', alpha=.6, label='sem filtro')
    ax.plot(epochs.times, epochs_filtradas[target][epo].get_data(picks=ch)[0, 0] * 1e6, 'b', label='1-10 Hz')
    ax.axvline(0, color='k', lw=.8); ax.set_title(ch); ax.set_xlabel('Tempo (s)'); ax.set_ylabel('µV')
    ax.grid(alpha=.4); ax.legend()
plt.tight_layout(); plt.show()"""),
M("""**Observações:**
- Numa *única* época o P300 quase não aparece, porque a relação sinal-ruído de um ERP isolado é baixa. Ele fica evidente com a **média** (notebook 03).
- O filtro remove as oscilações rápidas e, principalmente, a **deriva lenta**: em Pz a época sem filtro desce cerca de 15 µV ao longo de 1 s
  e esconde a forma de onda. Depois do filtro o sinal oscila em torno de zero.

**Não aplicamos rejeição de épocas por amplitude.** O artigo rejeitou épocas com mais de ±100 µV apenas no RSVP e declara que
*"epoch removal was not considered for the P300 speller data"*. Abaixo só mostramos quantas seriam rejeitadas, para conhecimento."""),
C("""amp = np.abs(epochs_filtradas.get_data()).max(axis=(1, 2)) * 1e6
print(f'Épocas com |amplitude| > 100 µV: {np.sum(amp > 100)} de {len(amp)}')
# critério do artigo para o RSVP: ignorar os frontais próximos aos olhos
picks = [c for c in epochs_filtradas.ch_names if c not in ('FP1', 'FP2', 'AF3', 'AF4')]
amp2 = np.abs(epochs_filtradas.get_data(picks=picks)).max(axis=(1, 2)) * 1e6
print(f'Ignorando FP1/FP2/AF3/AF4: {np.sum(amp2 > 100)} de {len(amp2)}')"""),
M("""Todas as épocas acima de 100 µV são causadas só pelos eletrodos frontais (piscadas); sem eles, nenhuma passaria do limite. Mantemos todas, seguindo o artigo."""),
C("""epochs_filtradas.save('data/s48_filtered-epo.fif', overwrite=True)"""),
]
nb['cells'] = cells
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '02_preprocessing.ipynb')
