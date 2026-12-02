"""Gera 01_load_dataset.ipynb (equivalente ao 01 do SomeFeatures para o s48)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
M("""### Carregamento do dataset Won et al. (2022) — participante 48 (P300 speller)

Equivalente ao `01_load_dataset.ipynb` de **SomeFeatures**, adaptado para o dataset
*EEG Dataset for RSVP and P300 Speller BCIs* (Sci Data 9:388, 2022).

| | SomeFeatures (S08) | Este notebook (s48) |
|---|---|---|
| Equipamento | g.Tec, 8 canais, 250 Hz, já filtrado | Biosemi ActiveTwo, **32 canais, 512 Hz, sinal cru (µV)** |
| Arquivo | MAT v5 → `scipy.io.loadmat` | **MAT v7.3 (HDF5) → `mat73.loadmat`** |
| Speller | 6x6, 7 palavras | 6x6; calibração (`train`): BRAIN, POWER; teste (`test`): SUBJECT, NEURONS, IMAGINE, QUALITY |

Usamos **somente o P300 speller**. As chaves `RSVP`, `rest` e `senloc` do arquivo são ignoradas."""),
C("""import mat73
import numpy as np
import mne

raw_data = mat73.loadmat('../data/s48.mat')   # link simbólico para "meus dados/s48.mat"
raw_data.keys()"""),
M("""Cada fase (`train` com 2 runs e `test` com 4 runs) é uma lista de *runs*. Cada run é um dicionário com:
- `data`: (32 canais × amostras) em µV
- `srate`: taxa de amostragem
- `markers_target`: vale **1 (alvo)** ou **2 (não-alvo)** *apenas na amostra de início de cada flash* e 0 no resto
- `markers_seq`: código 1–12 da linha/coluna que piscou (1–6 linhas, 7–12 colunas)
- `chanlocs`: nomes e posições dos eletrodos; `text_to_spell` / `text_result`: palavra pedida / soletrada online"""),
C("""run0 = raw_data['test'][0]
fs = float(run0['srate'])
ch_names = [c['labels'] for c in run0['chanlocs']]
print(f'Taxa de amostragem: {fs} Hz')
print('Canais:', ch_names, '\\nNúmero de canais:', len(ch_names))

for fase in ('train', 'test'):
    for i, r in enumerate(raw_data[fase]):
        m = r['markers_target']
        print(f"{fase}[{i}] {r['text_to_spell']:8s} -> soletrado online: {r['text_result']:8s} | "
              f"amostras={r['data'].shape[1]}, alvos={np.sum(m == 1)}, não-alvos={np.sum(m == 2)}")"""),
M("""### Organização dos dados — *mudança principal em relação ao SomeFeatures*

No SomeFeatures, as amostras com `y == 0` foram **removidas**, e as amostras com `y==1` e `y==2` foram concatenadas
e cortadas em blocos de 32 pontos. Com isso, um bloco **não começa no início do flash** e pode juntar
pedaços de flashes diferentes. Para um potencial evocado como o P300 (que aparece cerca de 300 ms *depois* do estímulo),
a referência temporal é essencial.

Aqui fazemos a **epocagem alinhada ao estímulo**, como o artigo e o repositório:
1. o sinal contínuo de cada run é mantido (é nele que o filtro do notebook 02 será aplicado, evitando efeito de borda em janelas curtas);
2. cada índice onde `markers_target ∈ {1, 2}` vira um **evento**;
3. a época é a janela de **−200 a 1000 ms** em torno do evento, com **correção de baseline em −200 a 0 ms** (artigo, *Technical Validation*).

> Usamos `mne.Epochs` em vez de `functions.func_preproc.extractEpoch3D` do repositório, porque aquela função tem um
> erro na baseline: com `begin_base=-103` e `end_base=-2`, os índices negativos pegam as *últimas* amostras da época, e não o período pré-estímulo.

Os dados estão em µV, e o MNE trabalha em **volts**, por isso multiplicamos por `1e-6`.
Mantemos o rótulo do tutorial: `miss` (0) = não-alvo, `hit` (1) = alvo."""),
C("""info = mne.create_info(ch_names, sfreq=fs, ch_types='eeg')
montage = mne.channels.make_standard_montage('biosemi32')

raws, metadata_runs = [], []
for fase in ('train', 'test'):
    for i, r in enumerate(raw_data[fase]):
        raw = mne.io.RawArray(np.asarray(r['data']) * 1e-6, info.copy(), verbose=False)
        raw.set_montage(montage, match_case=False)

        # eventos: [amostra, 0, classe]  (1 -> hit=1, 2 -> miss=0)
        m = r['markers_target']
        idx = np.where(m > 0)[0]
        cls = np.where(m[idx] == 1, 1, 0)
        events = np.c_[idx, np.zeros_like(idx), cls]
        ann = mne.annotations_from_events(events, fs, event_desc={0: 'miss', 1: 'hit'})
        raw.set_annotations(ann)
        raw.save(f'data/s48_{fase}{i}-raw.fif', overwrite=True, verbose=False)
        raws.append(raw)
        metadata_runs.append((fase, i, r['text_to_spell'], r['markers_seq'][idx]))

len(raws)"""),
M("""Agora o objeto de épocas. Aqui **não aplicamos filtro** (o notebook 02 compara o antes e o depois).
O `metadata` guarda a fase (`train`/`test`), o run, a palavra e o código da linha/coluna de cada época. Assim podemos
filtrar depois, por exemplo `epochs['fase == "test"']`, que é o subconjunto usado nos ERPs do artigo."""),
C("""import pandas as pd

tmin, tmax, baseline = -0.2, 1.0, (-0.2, 0.0)
event_id = {'miss': 0, 'hit': 1}

ep_list = []
for raw, (fase, i, word, seq) in zip(raws, metadata_runs):
    events, _ = mne.events_from_annotations(raw, event_id=event_id, verbose=False)
    ep = mne.Epochs(raw, events, event_id, tmin, tmax, baseline=baseline,
                    preload=True, reject=None, verbose=False)
    ep.metadata = pd.DataFrame({'fase': fase, 'run': i, 'palavra': word, 'seq_code': seq.astype(int)})
    ep_list.append(ep)

epochs = mne.concatenate_epochs(ep_list, verbose=False)
epochs"""),
C("""data_f = epochs.get_data()            # (épocas, canais, tempo)
data_y = epochs.events[:, 2]
print('Formato:', data_f.shape)
print('miss (não-alvo):', np.sum(data_y == 0), '| hit (alvo):', np.sum(data_y == 1))
print(epochs.metadata.groupby('fase').size())"""),
M("""**Resultado:** 6.840 épocas de 615 pontos (1,2 s × 512 Hz) em 32 eletrodos; 1.140 *hit* e 5.700 *miss* (proporção 1:5,
porque em cada repetição só 2 dos 12 flashes contêm a letra alvo). No subconjunto `test` temos 840 *hit* × 4.200 *miss*,
exatamente as dimensões `[32 × 615 × 840]` e `[32 × 615 × 4200]` relatadas no artigo; no `train` temos 300 × 1.500, como no treino do classificador do artigo. (O `text_result` da calibração é aleatório porque ainda não havia classificador treinado.)

> Os flashes acontecem a cada 96 amostras (187,5 ms), então épocas de 1,2 s **se sobrepõem**. Isso é inerente ao
> paradigma e o artigo também trabalha assim.

Salvamos nos mesmos formatos do tutorial (`.npy` e `-epo.fif`)."""),
C("""np.save('data/data_f_s48.npy', data_f)
np.save('data/data_y_s48.npy', data_y)
epochs.save('data/s48-epo.fif', overwrite=True)"""),
]
nb['cells'] = cells
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '01_load_dataset.ipynb')
