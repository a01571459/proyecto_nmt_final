# NMT EN→ES: de cero a preentrenado (TC3009C – Proyecto Final)

Comparación de cuatro arquitecturas seq2seq sobre Tatoeba/ManyThings (`spa.txt`):

| Modelo | Descripción |
|---|---|
| A | BiLSTM Encoder–Decoder + atención Luong (producto punto), desde cero |
| B | Transformer compacto (d=128, h=4, ff=512, L=2), desde cero |
| C | Transformer base (d=512, h=8, ff=2048, L=6), desde cero |
| D | Fine-tuning de `Helsinki-NLP/opus-mt-en-es` (3 configuraciones de hiperparámetros) |

## Reproducir
1. Abrir `notebooks/NMT_Proyecto_Final.ipynb` en Google Colab con GPU (T4).
2. Ejecutar todo (`Run all`); la celda de setup clona este repositorio para obtener `src/`.
3. Checkpoints e historiales se guardan en `MyDrive/Proyecto_NLP_NMT` tras cada época; si Colab se desconecta, re-ejecutar reanuda sin re-entrenar lo terminado.

Local: `pip install -r requirements.txt` y abrir el notebook desde la raíz del repo.

## Estructura
```
src/data.py         normalize(), vocabularios (solo train), datasets
src/models.py       BiLSTMAttnSeq2Seq, TransformerNMT, PositionalEmbedding (1, max_len, d_model)
src/train.py        fit() con AMP, early stopping sobre val, checkpoints/reanudación
src/finetune_hf.py  Modelo D (MarianMT) + búsqueda de hiperparámetros
src/evaluate.py     BLEU simétrico, BLEU por longitud, latencia, curvas, heatmaps
notebooks/          notebook ejecutable end-to-end
```

## Protocolo e integridad
- Bloque de partición del enunciado, literal. Esperado: `Train 29130 | Val 3641 | Test 3642`, `SHA-256 Test Audit ID: dbac04ac5648`.
- Vocabularios construidos solo con `train_pairs` (min_freq=2); lo demás → `<unk>`. El notebook lo verifica con `assert`.
- `test_pairs` solo se usa en la sección 8 (evaluación final). Épocas y configuración de D se eligen con validation loss.
- BLEU (`sacrebleu`): la misma `normalize()` (minúsculas, sin acentos, sin puntuación) se aplica a hipótesis y referencias de los 4 modelos. Decodificación greedy en todos.

## Decisiones de diseño y salvedades
- Transformers B/C usan **Pre-LN** (`norm_first=True`) por estabilidad con pocos datos; `norm_first=False` da Post-LN del artículo.
- C usa Adam lr=1e-4 (enunciado) con warmup lineal de 800 pasos.
- Solo ~31 oraciones de test tienen >18 palabras → el BLEU "largas" tiene alta varianza (el notebook reporta n e IC bootstrap del BLEU global).
- Loss/perplejidad de D es por subword y la de A/B/C por palabra: no son comparables entre sí.
- **Posible contaminación en D:** `opus-mt-en-es` se preentrenó con OPUS, que incluye Tatoeba; parte de test pudo verse en el preentrenamiento.

## Resumen ejecutivo de hallazgos
Resultados en test (3,642 pares; ID de auditoría `dbac04ac5648`; decodificación greedy):

| Métrica | A BiLSTM+Attn | B Transf. compacto | C Transf. base | D Fine-tuning |
|---|---|---|---|---|
| BLEU global | 33.67 | 32.10 | 38.17 | **58.00** |
| BLEU medias (8-18, n=3611) | 33.87 | 32.33 | 38.38 | 57.96 |
| BLEU largas (>18, n=31) | 25.08 | 21.79 | 27.85 | 58.47 |
| Parámetros entrenables | 10.7 M | 3.7 M | 55.2 M | 77.9 M |
| Tiempo/época (T4) | 9.2 s | 14.5 s | 54.8 s | 95.1 s |
| Latencia (ms/oración) | 10.4 | 35.3 | 95.4 | 92.7 |

- A, B y C sobreajustan tras 8-14 épocas; se usa la mejor época según validation loss. C sobreajusta más y aun así es el mejor de los tres desde cero.
- A vs B: los IC bootstrap 95 % se traslapan; diferencia no concluyente.
- D (config D2, lr 2e-5) supera a C por ~20 BLEU, pero opus-mt se preentrenó con OPUS (incluye Tatoeba): posible contaminación del test.
- La latencia de B y C incluye el costo de recalcular el decoder en cada paso (sin caché KV).
- El BLEU de oraciones largas se calcula con solo 31 oraciones.

Notebook ejecutado (con salidas): `notebooks/NMT_Proyecto_Final.ipynb`. Figuras en `figures/`.
