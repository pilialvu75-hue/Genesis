# Genesis: primo ciclo locale automatico

Priorità aggiornata al 9 dicembre 2026: **prima il motore Genesis**, senza aspettare Chimera 1.
Qwen3-0.6B è una base di collaudo; il risultato è un adattatore sperimentale, non una release Chimera o Gary Baldi.

`run-cycle` prepara una copia dei dati, rifiuta sovrapposizioni esatte di ID e prompt, misura la base,
addestra un LoRA, salva i pesi, ricarica l’adattatore e confronta le risposte sugli stessi esempi.
Ogni esecuzione usa una cartella nuova. Un errore non sostituisce la base o un esperimento precedente.

## Windows e Linux

Dall’ambiente Python del repository (esempio per installazione CPU iniziale):

```text
python -m pip install -e .
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.1 peft==0.17.1 accelerate==1.11.0 safetensors==0.6.2
python -m chimera_lab run-cycle --train-file data/chimera1_cpu_proof_train.jsonl --eval-file data/genesis_cycle_eval.jsonl --output outputs/genesis-001 --steps 4 --allow-download
```

`--allow-download` consente di scaricare solo la base fissata in codice. Conservata la cache dello stesso
ambiente, omettere il flag e usare una cartella nuova per lavorare offline. Il programma non usa GPU
cloud, non invia dati d’allenamento e non promuove candidati. Non pubblicare le cartelle di esecuzione:
contengono copie dei dataset privati, risposte e pesi. Il limite di tempo è cooperativo tra
operazioni; un supervisore esterno è necessario se un singolo download o calcolo nativo si blocca.

- `cycle.json`: fase, hash, passaggi, variazione dei pesi, confronto ed esito.
- `adapter/adapter_model.safetensors`: pesi effettivamente addestrati, non il modello base completo.
- `baseline.json` e `candidate.json`: risposte, tempi, risultati e regressioni per esempio.

Un miglioramento senza regressioni mette il candidato **in revisione manuale**, non in produzione.
Il set dimostrativo è piccolo e non misura intelligenza generalista. Questo è un ciclo tecnico CPU,
non ancora un servizio pianificato, una procedura CUDA autonoma o una prova fisica sull’ASUS.

## Riprendere dopo un'interruzione (Linux / Toshiba)

Il ciclo scrive `training.safetensors` dopo ogni aggiornamento AdamW. Il singolo file
salva i pesi LoRA, i momenti dell'ottimizzatore e lo stato casuale; se si interrompe
durante la scrittura resta utilizzabile l'ultimo checkpoint completato. Non è un
adapter distribuibile e non si deve caricare da fonti esterne.

Ripeti il comando `run-cycle` con gli stessi file e lo stesso `--steps` totale,
aggiungendo `--resume-from <cartella-precedente>` e scegliendo una **nuova**
`--output`. Mantieni lo stesso ambiente Python e le stesse dipendenze e lo stesso numero di thread.
Il limite di tempo vale per questa esecuzione; se necessario aumentalo entro
il massimo già previsto. Il ciclo ricontrolla la separazione dei dataset e
rivaluta il modello base; la prima decisione resta sempre umana. Se manca un
checkpoint completo, il ciclo va riavviato da zero. Per questa prova non
sincronizzare la cartella dei risultati su servizi esterni.
