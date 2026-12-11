# functions/

Copiado **sem alterações** do repositório oficial do artigo:
**EEG-dataset-for-RSVP-P300-speller** (Kyungho Won), pasta `Python/functions/`, licença MIT (ver `LICENSE`).

> Won, K., Kwon, M., Ahn, M. et al. EEG Dataset for RSVP and P300 Speller Brain-Computer Interfaces.
> Sci Data 9, 388 (2022). https://doi.org/10.1038/s41597-022-01509-w

Usado pelos notebooks:
- `func_filters.butter_bandpass_filter` (notebook 02)
- `func_preproc.decimation_by_avg` (notebook 04)

Problemas conhecidos (contornados nos notebooks, não alterados aqui):
- `func_preproc.extractEpoch3D`: a baseline usa índices negativos e pega o final da época → usamos `mne.Epochs`.
- `func_preproc.detect_letter_P3speller`: usa `np.chararray`, removido no NumPy 2.x → reimplementado no notebook 05.
