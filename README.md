# Vision Skeleton

App Android che, in tempo reale e tutto sul telefono:

- **Contorni**: riconosce gli oggetti con due modelli a scelta (pulsante giallo): YOLOE senza prompt, 4585 categorie con nomi in inglese, oppure YOLO11n con 80 classi COCO in italiano, più veloce. In entrambi i casi e ne traccia la forma con linee colorate, un colore per classe, con etichetta e confidenza.
- **Scheletro**: sulle persone disegna uno scheletro in stile armatura di Blender (ossa ottaedriche, sinistra blu, destra arancione, colonna verde) con radice nel bacino.

## Installare

Ogni push su `main` compila l'APK con GitHub Actions e lo pubblica nella release **latest**.
Dal telefono apri la pagina Releases del repository, scarica `vision-skeleton.apk` e installalo
(Android chiederà di consentire l'installazione da questa fonte).

## Come funziona

- Fotocamera: CameraX (anteprima + analisi 4:3, frame più recente).
- Inferenza: LiteRT (Interpreter API) con delegate GPU, fallback CPU/XNNPACK. In alto a sinistra vedi fps, tempi e acceleratore usato.
- `seg_pf.tflite`: YOLOE-11s-seg prompt-free, riesportato con `scripts/export_yoloe_pf.py` in un formato compatto
  (box, punteggio, indice classe, coefficienti maschera) per non trasferire 4585 punteggi per candidato. Etichette in `seg_pf_labels.txt`.
- Modelli: `app/src/main/assets/seg.tflite` (YOLO11n-seg) e `pose.tflite` (YOLO11n-pose), input 480×480, FP32.
  Si rigenerano con `scripts/export_models.py` (serve `pip install ultralytics litert-torch`).
- I contorni sono estratti dalle maschere con marching squares (precisione sub-pixel).

## Licenze

I modelli YOLO di Ultralytics sono AGPL-3.0: va bene per uso personale; per distribuire l'app serve rispettare l'AGPL o una licenza commerciale.

## Prossimi passi

- NPU Hexagon (Qualcomm) tramite LiteRT, se supportata dal Snapdragon 7s Gen 3
- Modelli quantizzati INT8
- Vocabolario aperto: scrivere nell'app gli oggetti da cercare (YOLOE con prompt testuali)
- Scheletro per animali
- Export dello scheletro in BVH per Blender
