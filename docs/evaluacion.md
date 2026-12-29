# Evaluación

Cómo se mide este proyecto y qué dio. Todas las cifras salen de corridas
reales; las que vienen de un modelo de chat son de `gpt-5.6-luna`.

Dos mediciones separadas, porque responder bien depende de dos cosas
distintas y cada una se arregla en otro sitio:

| Medición | Comando | ¿Cuesta dinero? |
|---|---|---|
| Recuperación: ¿volvió el fragmento correcto? | `eval-retrieval` | solo embeddings |
| Respuesta: ¿la usó bien el modelo? | `eval-answers` | sí, una llamada por pregunta |

- [Volver al README](../README.md)
- [Decisiones de diseño, índice, configuración y comandos](arquitectura.md)
- [Límites conocidos](arquitectura.md#límites-conocidos)

## Medir la recuperación

Responder bien depende de dos cosas distintas: que se recupere el fragmento
correcto, y que el modelo lo use. Se miden por separado, porque se arreglan de
forma distinta. Esta etapa mide solo la recuperación.

```powershell
# El conjunto de ajuste es el predeterminado
uv run python -m tool_manuals_rag.cli eval-retrieval

# El conjunto reservado, que no se usa para ajustar nada
uv run python -m tool_manuals_rag.cli eval-retrieval --set held-out

uv run python -m tool_manuals_rag.cli eval-retrieval --set all --json-out data/eval/report.json
```

### Archivo y sección se miden por separado

Son dos preguntas distintas y se arreglan en lugares distintos:

- **¿Volvió el manual correcto?** Si no, el problema es de recuperación: el
  documento ni siquiera entra en la conversación.
- **¿Volvió la parte del manual que tiene la respuesta?** Si el manual volvió
  pero la sección no, el problema es el orden dentro del documento.

El caso que lo justifica es «how often should I clean the chuck». La respuesta
está en `## Maintenance` («Clean the chuck jaws every 50 hours of use»), pero
con embeddings falsos la sección `Safety` del mismo manual sale primera, porque
menciona «chuck» dos veces. Medido como un solo número parece casi un acierto;
medido como dos es preciso: **manual en posición 1, sección en posición 2**. Lo
primero dice que el documento es alcanzable, lo segundo que el orden interno
está mal.

Una sección con el mismo nombre en otro manual no cuenta: los tres manuales
tienen `Maintenance`, y solo uno tiene la respuesta.

### El conjunto reservado

`data/eval/questions.json` trae 24 preguntas en dos grupos:

| Grupo | Preguntas | Para qué |
|---|---:|---|
| `held_out: false` (ajuste) | 16 (7 en español, 3 sin respuesta) | Elegir umbral y parámetros |
| `held_out: true` (reservado) | 8 (4 en español, 2 sin respuesta) | Medir el resultado |

Las reservadas **no se usan para ajustar nada**. Un umbral elegido mirando una
pregunta ya la vio, y el número que esa pregunta reporta después deja de
predecir nada: mide cuán bien se ajustó, no cuán bien funciona. Por eso los dos
comandos de evaluación corren el conjunto de ajuste por omisión y hay que pedir
`--set held-out` a propósito.

**El conjunto crece, no se reescribe.** Una pregunta reservada deja de medir
nada en cuanto se mira su resultado, así que pasa al conjunto de ajuste y se
escriben nuevas reservadas para reemplazarla. Las 6 primeras reservadas se
movieron así tras la primera medición de respuestas, y se añadieron 8. Por eso
ningún test fija un total: un test clavado en «16 preguntas» falla con la
siguiente adición honesta, y eso enseña a editar el test.

Cada pregunta trae también **el dato que la respuesta debe contener**. Una
entrada puede listar varias escrituras aceptadas, y hace falta:

```json
{
  "id": "wrench-final-torque-es",
  "language": "es",
  "expected_answer_contains": [
    ["no", "not", "never"],
    ["dinamométrica", "torquímetro", "torque wrench", "llave de torque"]
  ]
}
```

Los manuales están en inglés y 11 de las 24 preguntas son en español: el número
es el mismo pero las palabras no. `"torque wrench"` como dato único habría
marcado como error una respuesta española correcta, y el fallo habría parecido
del modelo.

Hay un test que trocea los manuales de verdad y comprueba que cada pregunta
nombra una sección que existe y que **el dato esperado está realmente ahí**, con
el mismo comparador que usa la evaluación. Sin red y sin embeddings. Una
pregunta mal escrita es el peor error posible en una evaluación, porque parece
un resultado.

### Resultado con embeddings falsos

Conjunto de ajuste, umbral 0.15, top-k 4:

```
passed            : 6/10

answerable        : 8 questions
  right manual    : 5/8 found, 62% at rank 1
  right section   : 5/8 found, 38% at rank 1
unanswerable      : 1/2 refused

Per question (rank of the right manual / of the right section):
  id                       lang   manual  section      top  result
  chuck-cleaning           en          1        2   0.3480  pass
  thermal-shutdown         en          1        1   0.5610  pass
  grinder-tool-rest        en          1        1   0.6556  pass
  impact-sockets           en          1        1   0.5200  pass
  anvil-grease-es          es          -        -        -  FAIL
  battery-cold-es          es          -        -   0.2889  FAIL
  wheel-replace-es         es          -        -        -  FAIL
  drill-as-mixer           en          1        4   0.3359  pass
  unanswerable-warranty    en        n/a      n/a   0.4367  FAIL
  unanswerable-price-es    es        n/a      n/a        -  pass
```

Conjunto reservado, con el mismo umbral: **3 de 6**, manual 3/5, sección 3/5, y
la única pregunta sin respuesta no se rechaza. El patrón se repite, que es justo
lo que un conjunto reservado sirve para confirmar.

Los fallos no son ruido; son dos limitaciones concretas:

1. **Las preguntas en español fallan, las inglesas pasan.** No es casualidad:
   `FakeEmbeddings` compara por coincidencia léxica, y «engrasar el yunque» no
   comparte ni una palabra con «Grease the anvil». Un modelo de embeddings real
   sí mapea ambas al mismo espacio semántico. Esta es la razón principal para
   usar uno.

2. **El umbral no separa las preguntas sin respuesta.** La de la garantía
   puntúa 0.4367 contra las especificaciones del taladro, porque comparte
   palabras («the», «cordless», «drill», «how») aunque no comparta tema. Barrí
   el umbral de 0.10 a 0.35 sobre el conjunto de ajuste y no hay ningún valor
   que lo arregle sin romper preguntas legítimas:

   | Umbral | pasan | respondibles | sin respuesta |
   |-------:|------:|-------------:|--------------:|
   | 0.10   | 6/10  | 5/8          | 1/2           |
   | 0.20   | 6/10  | 5/8          | 1/2           |
   | 0.30   | 6/10  | 5/8          | 1/2           |
   | 0.35   | 4/10  | 3/8          | 1/2           |

   El problema no es dónde está el umbral, es que la puntuación no mide
   relevancia. Medido, no supuesto.

La diferencia entre el 62 % de recall@1 de archivo y el 38 % de sección es la
que antes quedaba escondida: el manual correcto llega primero más a menudo de lo
que llega la sección correcta. `drill-as-mixer` lo muestra en el extremo: manual
en posición 1, sección en posición 4, al borde de quedar fuera del top-k.

El comando sale con código 1 si hay cualquier fallo, para que la etapa 7 pueda
usarlo como puerta en CI.

### Comparar los dos backends

Cada backend tiene su propio directorio de índice, porque sus vectores no son
comparables: 256 dimensiones por hashing y 256 de `text-embedding-3-small` son
números distintos en espacios distintos. Mezclarlos daría resultados sin
sentido, no un error.

```
data/index/fake/     <- EMBEDDING_BACKEND=fake   (por omisión)
data/index/openai/   <- EMBEDDING_BACKEND=openai
```

```powershell
# Reemplaza el backend solo para este comando, sin tocar .env
uv run python -m tool_manuals_rag.cli ingest --embeddings openai
uv run python -m tool_manuals_rag.cli eval-retrieval --embeddings openai
```

Además, el índice guarda el `model_id` con el que se construyó, y cargarlo con
otro falla. Para OpenAI el `model_id` incluye las dimensiones
(`text-embedding-3-small@256`): el mismo modelo con otro número de dimensiones
produce vectores que tampoco son comparables.

### Resultado: falsos contra reales

Los dos backends, pregunta por pregunta. `manual` y `sect` son la posición en
que llegó el manual correcto y la sección que contiene la respuesta;
`n/a` marca las preguntas sin respuesta, donde lo correcto es no devolver nada.

```powershell
uv run python -m tool_manuals_rag.cli compare `
  data/eval/report-fake-tuning.json data/eval/report-openai-tuning.json
```

**Conjunto de ajuste (10), falso a 0.15 contra real a 0.36:**

| id | idioma | manual | sect | falso | manual | sect | real | |
|---|---|---:|---:|---|---:|---:|---|---|
| chuck-cleaning | en | 1 | 2 | pasa | 1 | 1 | pasa | |
| thermal-shutdown | en | 1 | 1 | pasa | 1 | 1 | pasa | |
| grinder-tool-rest | en | 1 | 1 | pasa | 1 | 1 | pasa | |
| impact-sockets | en | 1 | 1 | pasa | 1 | 1 | pasa | |
| anvil-grease-es | es | – | – | **falla** | 1 | 1 | pasa | arreglada |
| battery-cold-es | es | – | – | **falla** | 1 | 2 | pasa | arreglada |
| wheel-replace-es | es | – | – | **falla** | 1 | 2 | pasa | arreglada |
| drill-as-mixer | en | 1 | 4 | pasa | 1 | 1 | pasa | |
| unanswerable-warranty | en | n/a | n/a | **falla** | n/a | n/a | **falla** | |
| unanswerable-price-es | es | n/a | n/a | pasa | n/a | n/a | pasa | |

6/10 → **9/10**. Manual en posición 1: 62 % → **100 %**. Sección en posición 1:
38 % → **75 %**. Tres arregladas, ninguna rota.

**Conjunto reservado (6), medido una sola vez y sin ajustar nada después:**

| id | idioma | manual | sect | falso | manual | sect | real | |
|---|---|---:|---:|---|---:|---:|---|---|
| grinder-wheel-dressing | en | 1 | 3 | pasa | 1 | 1 | pasa | |
| drill-clutch-hardwood | en | 1 | 1 | pasa | 1 | 1 | pasa | |
| grinder-aluminium | en | 1 | 1 | pasa | 1 | 1 | pasa | |
| wrench-final-torque-es | es | – | – | **falla** | 1 | 1 | pasa | arreglada |
| grinder-spindle-thread-es | es | – | – | **falla** | – | – | **falla** | |
| unanswerable-serial-es | es | n/a | n/a | **falla** | n/a | n/a | pasa | arreglada |

3/6 → **5/6**. El reservado confirma lo que mostró el de ajuste, con un
resultado algo peor, que es lo normal: el umbral se eligió mirando el otro.

Lo que cambia es el español. En total hay **5 preguntas en español con
respuesta** (3 en el conjunto de ajuste y 2 en el reservado) y con embeddings
reales se encuentran **4**; la que falla es `grinder-spindle-thread-es`. Las
cuatro que se encuentran traen el manual correcto en primera posición. La
hipótesis de la etapa anterior era que el problema era la comparación léxica;
la medición la confirma.

### Cómo se eligió el umbral 0.36

Con los dos conjuntos separados, y usando **solo** las 10 que entonces
formaban el conjunto de ajuste. El umbral
tiene que dejar pasar el fragmento que contiene la respuesta y cortar lo que
devuelven las preguntas sin respuesta. Estos son los dos números que decide:

```
  lowest score of a chunk holding an answer : 0.3704  (wheel-replace-es)
  highest score of an unanswerable question : 0.4189  (unanswerable-warranty)
  => they OVERLAP by 0.0485: no floor separates them
```

**Se solapan.** Ningún umbral los separa. La única ventana que ayuda es
`(0.3512, 0.3704]`, entre la segunda pregunta sin respuesta y el fragmento con
respuesta peor puntuado; **0.36 es su punto medio**. El margen a cada lado es de
unos 0.01, que es poco: un manual nuevo puede moverlo.

Un detalle que el barrido destapó: subir el umbral de 0.37 a 0.38 **empeora** el
resultado aunque no parezca tocar nada. La razón es que lo que importa no es la
puntuación del primer resultado, sino la del fragmento que contiene la
respuesta. `wheel-replace-es` tiene su primer resultado en 0.3981 pero la
sección correcta en posición 2, con 0.3704. El umbral corta la sección y deja
el primer resultado, que no responde.

| Umbral | pasan | rechazos correctos |
|-------:|------:|-------------------:|
| 0.15   | 8/10  | 0/2 |
| 0.34   | 8/10  | 0/2 |
| **0.36** | **9/10** | **1/2** |
| 0.37   | 9/10  | 1/2 |
| 0.38   | 8/10  | 1/2 |
| 0.42   | 8/10  | 2/2 |
| 0.45   | 7/10  | 2/2 |

0.42 rechaza las dos preguntas sin respuesta, pero a cambio pierde dos con
respuesta. Es peor en la métrica; si rechazar de más fuera preferible a
responder de menos, sería discutible, y habría que medirlo con preguntas nuevas
y no eligiendo entre estas dos filas.

Cada backend tiene su propio umbral (`DEFAULT_MIN_SCORE` en `config.py`), por la
misma razón que tiene su propio directorio de índice: sus puntuaciones no son
comparables. `RETRIEVAL_MIN_SCORE` los sobrescribe a los dos, que es lo que
permite barrer el umbral sin tocar el código.

**0.36 es provisional.** Se eligió midiendo solo la recuperación, que no ve la
segunda línea de defensa: el modelo puede negarse a responder aunque el umbral
haya dejado pasar fragmentos que no sirven. Un umbral más bajo recupera más y
deja que el modelo filtre; uno más alto filtra antes y nunca llega al modelo.
Cuál conviene se decide midiendo la respuesta, no la recuperación.

### Los fallos de recuperación que quedan

**`unanswerable-warranty`** — «How long is the warranty on the cordless drill
and how do I claim it?». Falla con los dos backends. Lo que devuelve:

```
1. 0.4188  cordless-drill-vx200.md (... > Troubleshooting)
2. 0.3890  impact-wrench-iw450.pdf (page 3)
3. 0.3875  cordless-drill-vx200.md (... > Maintenance)
```

La pregunta **sí** es sobre el taladro; lo que no existe en ningún manual es el
tema de la garantía. La similitud coseno mide «¿habla de lo mismo?», y la
respuesta honesta es que sí: habla del taladro. Un umbral no puede distinguir
«sobre el taladro, tema presente» de «sobre el taladro, tema ausente», porque
las dos son sobre el taladro. No es un fallo de calibración; es el límite de
rechazar por umbral.

Importante: esto mide **solo la recuperación**. En la aplicación completa queda
una segunda defensa, el centinela `NO_ANSWER`: al modelo se le muestran cuatro
fragmentos, ninguno menciona garantías, y la instrucción es decir `NO_ANSWER`.

**Esa segunda línea está medida y funciona.** Con `gpt-5.6-luna`,
`unanswerable-warranty` se rechaza en las tres corridas, y también se rechaza
`unanswerable-drill-noise`, que pregunta los decibelios del taladro: su manual
no los da, el del esmeril sí da 78 dB(A), y el modelo no se los trajo prestados.
El umbral no podía separar estas preguntas; el centinela sí. Ver
[medir la respuesta](#medir-la-respuesta).

**Las preguntas en español sobre el esmeril.** Son dos, y fallan igual:
`grinder-spindle-thread-es` («¿Qué tipo de rosca tiene la tuerca del husillo
derecho del esmeril?») y `grinder-guards-es` («¿Cada cuántas horas hay que
aspirar el interior de las guardas del esmeril?»). Las dos tienen su respuesta
en la sección `Maintenance` del esmeril, las dos fallan con los dos backends, y
ninguna llega siquiera al modelo: `grinder-guards-es` no recupera nada por
encima del umbral, y en `grinder-spindle-thread-es`, **sin ningún umbral**, los
cuatro más cercanos son:

```
1. 0.4299  impact-wrench-iw450.pdf (page 1)
2. 0.3686  impact-wrench-iw450.pdf (page 2)
3. 0.3583  impact-wrench-iw450.pdf (page 3)
4. 0.3572  cordless-drill-vx200.md (... > Operation)
```

El manual del esmeril no aparece. No es el umbral: la sección correcta está por
debajo de al menos cuatro fragmentos de otros manuales. Dos causas se suman, y
explican las dos preguntas:

1. **Gravedad temática.** «rosca», «tuerca», «husillo» son vocabulario de
   fijaciones, y el manual de la llave de impacto trata de eso de principio a
   fin: par, vaso, yunque, anillo de fricción. La pregunta apunta al esmeril por
   una sola palabra («esmeril») contra tres de fijaciones.
2. **Dilución dentro del fragmento.** La respuesta es una sola frase («The right
   spindle nut has a left-hand thread», «Vacuum the inside of the wheel guards
   every 50 hours») dentro de un fragmento de ~900 caracteres que habla sobre
   todo de rectificar y cambiar muelas, blotters y bridas. El vector del
   fragmento es un promedio de todo eso, y la señal de esa frase queda diluida.

El corpus son 17 fragmentos, uno por sección o página, y la sección
`Maintenance` del esmeril entra entera en uno solo con cuatro temas distintos:
cada cuánto rectificar, a qué diámetro reemplazar la muela, cómo montarla
(blotters, bridas y la rosca del husillo) y cada cuánto aspirar las guardas.
Tres de los cuatro ocupan una sola frase, y las dos preguntas que fallan
apuntan precisamente a dos de esas frases.

Los remedios evidentes serían fragmentos más pequeños o un top-k mayor. **No los
apliqué**: elegirlos mirando estos fallos sería ajustar contra el conjunto
reservado, que es exactamente lo que la reserva existe para impedir. Hay que
validarlos con el conjunto de ajuste o con preguntas nuevas.

### Lo que el 403 sí dejó arreglado

Ese fallo real destapó un defecto: los adaptadores mapeaban solo los errores
reintentables, así que un 403 salía de la CLI como traceback crudo, saltándose
por completo el contrato de errores. Ahora los fallos permanentes
(`AuthenticationError`, `PermissionDeniedError`, `NotFoundError`) se distinguen
de los transitorios:

- En embeddings se convierten en `AppError`, que la CLI imprime como un mensaje
  en `stderr` con el nombre del modelo y el comando que lista los disponibles.
- En chat se convierten en `ModelUnavailableError`, no en `TransientModelError`,
  para que `ChatService` **no** reintente: tres intentos contra una puerta
  cerrada son tres veces la espera por la misma respuesta.

Ningún mensaje incluye la clave; hay un test que lo comprueba.

## Medir la respuesta

Que se recupere el fragmento correcto no significa que la respuesta sea buena.
Es la segunda medición, la que cuesta dinero, y mide **cuatro cosas por
separado**, porque una respuesta falla de cuatro maneras y cada una se arregla
en otro sitio:

| Medida | Qué pregunta | Denominador |
|---|---|---|
| **dato** | ¿dice el dato que el manual da («50 hours»)? | preguntas con respuesta |
| **cita** | ¿cita el manual y la sección de donde sale? | preguntas con respuesta |
| **rechazo** | ¿se niega cuando los manuales no lo cubren? | preguntas sin respuesta |
| **idioma** | ¿está escrita en el idioma de la pregunta? | todas las contestadas |

Cada una con su propio denominador. Una pregunta sin respuesta no se puntúa en
dato ni en cita: vale `n/a`, no «correcto». Contarla como acierto inflaría el
número con preguntas que nunca se probaron en eso.

Una respuesta con el número correcto y la cita equivocada no es correcta con un
defecto cosmético: la cita es lo que el lector comprueba, y una cita mala lo
manda a una página que no lo dice.

```powershell
# Sin --yes no envía nada: imprime lo que gastaría y sale con código 2
uv run python -m tool_manuals_rag.cli eval-answers --set tuning

# La corrida de verdad, que llama al modelo
uv run python -m tool_manuals_rag.cli eval-answers --set tuning --yes `
  --out data/eval/answers.json

# Cruzar varias corridas del mismo conjunto
uv run python -m tool_manuals_rag.cli stability data/eval/answers-1.json `
  data/eval/answers-2.json data/eval/answers-3.json
```

`--out` escribe dos archivos: el `.json` para comparar y un `.md` al lado con
**cada respuesta entera**, para leerlas. El comparador de datos es literal, así
que lo único que detecta una buena respuesta marcada como mala es un humano
leyéndola.

### Cómo se comprueba el dato

Literalmente, como palabra o frase completa, tras pasar a minúsculas, quitar
acentos y colapsar espacios. Dos consecuencias que hay que conocer antes de leer
los números:

- Un dato tiene que estar escrito como lo lista la pregunta, por eso el archivo
  lleva las alternativas (`"2 mm"` y `"2mm"`, `"glaze"` y `"glazes"`). Un dato
  no anticipado se lee como respuesta mala.
- La comparación por palabra completa es lo que impide encontrar `"0"` dentro de
  `"40"`.

Ningún modelo juzga a otro modelo aquí. Un modelo juzgando a un modelo es una
segunda cosa que validar, y estas preguntas tienen un dato cada una, que una
comprobación literal puede buscar y un lector puede confirmar.

### Por qué tres corridas y no una

Una corrida contra un modelo no es una medición. En la primera tanda,
`chuck-cleaning` consumió **920 tokens de prompt con umbral 0.36 y los mismos
920 con 0.30**: sus cuatro fragmentos están por encima de los dos umbrales y el
top-k es 4, así que el prompt fue idéntico. Con un umbral respondió bien y con
el otro se negó. La diferencia entre los dos umbrales, 8/10 contra 7/10, cabía
entera dentro de la variación del propio modelo.

Por eso ahora `temperature=0` es el valor por omisión, y por eso cada conjunto
se corre tres veces. `stability` sale con código 1 si alguna pregunta es
inestable: mientras haya una, los demás números llevan una barra de error que
nadie midió.

### Resultado: `gpt-5.6-luna`, umbral 0.36, 3 corridas

Conjunto de **ajuste**, 16 preguntas:

```
  id                             lang    passed  per run
  chuck-cleaning                 en      3/3    ok ok ok
  thermal-shutdown               en      3/3    ok ok ok
  grinder-tool-rest              en      3/3    ok ok ok
  impact-sockets                 en      3/3    ok ok ok
  anvil-grease-es                es      3/3    ok ok ok
  battery-cold-es                es      3/3    ok ok ok
  wheel-replace-es               es      3/3    ok ok ok
  drill-as-mixer                 en      2/3    ok ok --
  unanswerable-warranty          en      3/3    ok ok ok
  unanswerable-price-es          es      3/3    ok ok ok
  grinder-wheel-dressing         en      3/3    ok ok ok
  drill-clutch-hardwood          en      3/3    ok ok ok
  grinder-aluminium              en      3/3    ok ok ok
  wrench-final-torque-es         es      3/3    ok ok ok
  grinder-spindle-thread-es      es      0/3    -- -- --
  unanswerable-serial-es         es      3/3    ok ok ok

always passed : 14    never passed : 1    unstable : 1
```

| | corrida 1 | corrida 2 | corrida 3 |
|---|---|---|---|
| pasan | 15/16 | 15/16 | 14/16 |
| dato | 12/13 | 12/13 | 11/13 |
| cita | 12/13 | 12/13 | 11/13 |
| rechazo | 3/3 | 3/3 | 3/3 |
| idioma | 16/16 | 16/16 | 16/16 |
| truncadas | 0 | 0 | 0 |
| idioma mal dos veces | 0 | 0 | 0 |

Conjunto **reservado**, 8 preguntas, medición única:

```
* drill-bit-clicks               en      3/3    ok ok ok
* grinder-guards-es              es      0/3    -- -- --
* wrench-12v-pack                en      3/3    ok ok ok
* drill-charge-time-es           es      3/3    ok ok ok
* grinder-wheel-bore             en      3/3    ok ok ok
* wrench-ring-check-es           es      3/3    ok ok ok
* unanswerable-drill-noise       en      3/3    ok ok ok
* unanswerable-charger-watts-es  es      3/3    ok ok ok

always passed : 7    never passed : 1    unstable : 0
```

Las tres corridas dieron lo mismo: **7/8**, dato 5/6, cita 5/6, rechazo 2/2,
idioma 8/8, 0 inestables. El reservado sale mejor que el de ajuste porque el
único fallo que arrastra el de ajuste, `grinder-spindle-thread-es`, estuvo
reservado antes y ya se sabía que fallaba.

En 63 llamadas: **ninguna respuesta truncada, ninguna cita inválida, ningún
reintento de idioma**. El modelo no se inventó una cita ni una vez.

### Por qué se rechazó cada negativa

Las tres clases de negativa producían el mismo texto y eran indistinguibles
desde fuera, que es justo lo que no se podía explicar de `drill-as-mixer` en la
primera tanda. Ahora `Answer.refusal_reason` lo guarda:

| Motivo | Qué pasó | Dónde mirar |
|---|---|---|
| `no_excerpts` | nada superó el umbral; no hubo llamada | recuperación |
| `model_declined` | el modelo respondió `NO_ANSWER` | el prompt y los fragmentos |
| `invalid_citation` | citó nada, o un fragmento que nunca se le mostró | el modelo |

En el conjunto reservado: 1 `no_excerpts` (que es `grinder-guards-es`) y 2
`model_declined` (las dos preguntas sin respuesta, rechazadas correctamente).
Cero `invalid_citation`.

### La pregunta inestable

`drill-as-mixer` — «Can I use the cordless drill to mix plaster?». Las tres
llamadas consumieron **673 tokens de prompt exactamente**, o sea el mismo prompt:

```
corrida 1: 673 prompt + 35 completion  → "No. The VX-200 should not be used as a
                                          mixer for cement or plaster because the
                                          sustained load can overheat the motor
                                          windings. [1]"
corrida 2: 673 prompt + 35 completion  → la misma respuesta, palabra por palabra
corrida 3: 673 prompt +  6 completion  → NO_ANSWER
```

**`temperature=0` no hace determinista a este modelo.** Reduce el ruido —de la
incertidumbre general de la primera tanda a 1 pregunta de 16— pero no lo
elimina. Con 2 de 3 corridas, el intervalo de confianza del 95 % para esta
pregunta va del 20 % al 96 %: tres corridas dicen que es inestable, no cuánto.

Esta pregunta antes fallaba **siempre**, y el prompt es la razón. El fragmento
que se le entrega dice «Do not use the VX-200 as a mixer for cement or plaster»,
pero su cuerpo nunca dice «cordless drill»: eso solo aparece en la cabecera
(`source: cordless-drill-vx200.md`). Con la regla 1 diciendo «nunca uses
conocimiento general sobre herramientas», un modelo literal no puede establecer
que el VX-200 *es* el taladro sin salirse de los fragmentos. Se añadió una regla
que lo resuelve sin tocar los datos:

> *Each excerpt's header names the manual it was taken from and where in it. The
> header is part of the evidence: it tells you which tool the excerpt describes.*

Pasó de 0/2 a 2/3.

### Costo real de las tres corridas

| | |
|---|---:|
| llamadas al modelo | 64 (63 de evaluación + 1 de prueba) |
| tokens de prompt | 55 278 |
| tokens de salida | 1 458 |
| entrada, a $0.20/M | $0.011056 |
| salida, a $1.20/M | $0.001750 |
| **total** | **$0.0128** |

`gpt-5.6-luna` es el más barato de los que alcanza la clave: $0.20 y $1.20 por
millón contra $2.00 y $12.00 de `gpt-5.6-terra`, diez veces más caro.

Se corre con `reasoning_effort=none`, el mínimo que el modelo admite
(`none, low, medium, high, xhigh, max`). Los tokens de razonamiento **se
facturan como salida y salen del mismo presupuesto** que la respuesta, así que
un tope pensado para tres frases se puede gastar entero razonando y devolver
nada. En las 64 llamadas no hubo ni un token de razonamiento, y la respuesta más
larga fueron 49 tokens contra un tope de 600.

Una respuesta cortada por el tope se reporta como **truncada**, nunca como dato
incorrecto: el tope es una decisión del operador, no un error del modelo. Y no
se reintenta, porque la misma petición se corta en el mismo sitio.

## Costo de usar OpenAI

Los tests y el flujo por omisión no llaman a OpenAI. Cuando se activa, el gasto
es medible de antemano, y lo conté con `tiktoken` sobre el índice y el conjunto
de preguntas reales:

| Operación | Tokens | Modelo |
|---|---:|---|
| Embeber los 17 chunks (una ingesta completa) | 1 855 | `text-embedding-3-small` |
| Embeber las 24 preguntas de evaluación | ~380 | `text-embedding-3-small` |
| Prompt de una pregunta con 4 fragmentos | 402–972 (media 863) | chat |
| Una vuelta completa de los dos conjuntos, 3 veces | 55 278 + 1 458 | chat |

Una reingesta sin cambios cuesta **cero**: el hash SHA-256 del archivo decide, y
si nada cambió no se calcula ningún embedding.

A $0.02 por millón de tokens de entrada, embeber el corpus entero cuesta unos
**$0.00004**. El chat domina el gasto: las 64 llamadas a `gpt-5.6-luna` —las 63
de las seis corridas más la de prueba— costaron **$0.0128**. El techo de salida
lo pone `LLM_MAX_OUTPUT_TOKENS` (600 por respuesta).

Lo que abarata esto es que las respuestas son cortas por instrucción: 23 tokens
de media y 49 el máximo, contra un tope de 600.

`eval-answers` es el único comando que llama a un modelo de chat, y sin `--yes`
no envía nada: imprime cuántas llamadas haría y sale con código 2, para que un
script no confunda una simulación con una corrida hecha.

Los precios por modelo salen de la página oficial de precios de OpenAI; conviene
comprobarlos ahí antes de confiar en una cifra, porque cambian.
